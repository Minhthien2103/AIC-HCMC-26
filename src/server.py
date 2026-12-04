"""FastAPI Server for AI Challenge HCMC 2026 Retrieval System.

Provides high-performance REST and WebSocket endpoints for:
- Text search (single and temporal sequential queries) using FAISS & CLIP
- Visual similarity search (via reconstructed vector indexing)
- Mixed-modal search (text + image)
- Object-filtered search
- Video group search
- Live WebSocket streaming interfaces matching the Baseline Frontend
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import io
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

# Add repository root to pythonpath
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import config
from src.online_pipeline.score_fusion import (
    weighted_rrf, normalized_score, temporal_neighborhood_boost, score_local_video_frames,
)
from src.online_pipeline.segment_search import event_scores, segment_totals, top_indices, group_by_segment
from src.online_pipeline.query_encoder import QueryEncoder
from src.online_pipeline.query_expander import QueryExpander
from src.online_pipeline.query_preparation import QueryPreparationError, prepare_english, prepare_chunks
from src.online_pipeline.retrieval import RetrievalEngine
from src.online_pipeline.text_search import TextSearchEngine
from src.online_pipeline.asr_search import ASRSearchEngine
from src.online_pipeline.vlm_reranker import VLMReranker
from src.tasks.kis_t import KIStask
from src.tasks.trake import TrakeTask

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("aic_server")


# ==============================================================================
# Pydantic Request Models
# ==============================================================================

class TextQueryRequest(BaseModel):
    First_query: str
    Next_query: Optional[str] = ""
    vlm_rerank: Optional[bool] = False


class RerankRequest(BaseModel):
    query: str
    candidates: List[Dict[str, Any]]
    top_n: Optional[int] = 20


class SimilaritySearchRequest(BaseModel):
    vector: Any  # Accepts int faiss_idx or list of floats


class MixedQueryRequest(BaseModel):
    image: Optional[str] = None  # Base64 encoded image
    text: Optional[str] = ""
    ocr_text: str = ""
    asr_text: str = ""
    auto_ocr: bool = False
    auto_asr: bool = False


class DoubleImageQueryRequest(BaseModel):
    firstImage: Optional[str] = None
    secondImage: Optional[str] = None


class VQAQueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 50


def resolve_llm_model(model_name_or_alias: Optional[str]) -> str:
    """Resolve shortcut aliases ('3b', '4b') to full HuggingFace model IDs."""
    if not model_name_or_alias:
        return getattr(config, "LLM_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507")
    alias = str(model_name_or_alias).strip().lower()
    if alias in ("3b", "3", "qwen-3b", "qwen2.5-3b", "qwen2.5-3b-instruct"):
        return "Qwen/Qwen2.5-3B-Instruct"
    elif alias in ("4b", "4", "qwen-4b", "qwen3-4b"):
        return "Qwen/Qwen3-4B-Instruct-2507"
    return str(model_name_or_alias).strip()


def resolve_vlm_model(model_name_or_alias: Optional[str]) -> str:
    """Resolve shortcut aliases ('2b', '3b', '7b') to full HuggingFace VLM model IDs."""
    if not model_name_or_alias:
        return getattr(config, "VLM_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
    alias = str(model_name_or_alias).strip().lower()
    if alias in ("2b", "2", "qwen2-vl-2b", "qwen2-vl-2b-instruct"):
        return "Qwen/Qwen2-VL-2B-Instruct"
    elif alias in ("3b", "3", "qwen2.5-vl-3b", "qwen2.5-vl-3b-instruct", "qwen3-vl-2b"):
        return "Qwen/Qwen2.5-VL-3B-Instruct"
    elif alias in ("7b", "7", "qwen2-vl-7b", "qwen2-vl-7b-instruct"):
        return "Qwen/Qwen2-VL-7B-Instruct"
    return str(model_name_or_alias).strip()


# ==============================================================================
# Service Container
# ==============================================================================

class SearchService:
    def __init__(self, llm_model: Optional[str] = None, vlm_model: Optional[str] = None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        logger.info(f"Loading CLIP model: {config.CLIP_MODEL_NAME} ({config.CLIP_PRETRAINED})...")
        self.encoder = QueryEncoder(
            model_name=config.CLIP_MODEL_NAME,
            pretrained=config.CLIP_PRETRAINED,
            device=self.device
        )

        logger.info(f"Loading FAISS Index ({config.FAISS_INDEX_PATH}) and Metadata ({config.METADATA_PATH})...")
        self.retriever = RetrievalEngine(
            index_path=config.FAISS_INDEX_PATH,
            metadata_path=config.METADATA_PATH
        )

        logger.info("Initializing KIStask and TrakeTask (Object filter disabled - full CLIP semantic search)...")
        self.object_filter = None
        self.kis_task = KIStask(
            encoder=self.encoder,
            retriever=self.retriever,
            object_filter=None
        )
        self.trake_task = TrakeTask(
            encoder=self.encoder,
            retriever=self.retriever
        )

        # Initialize Local LLM Query Expander (Loads ONLY the chosen model: 3B or 4B)
        if getattr(config, "ENABLE_LLM_EXPANSION", True):
            try:
                selected_llm = resolve_llm_model(llm_model or getattr(config, "LLM_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507"))
                llm_device = getattr(config, "LLM_DEVICE", "cuda")
                logger.info(f"Using Query Expander SLM: {selected_llm} on {llm_device}")
                self.expander = QueryExpander(
                    model_id=selected_llm,
                    device=llm_device,
                    load_in_4bit=(llm_device == "cuda")
                )
            except Exception as e:
                logger.warning(f"Could not initialize QueryExpander: {e}")
                self.expander = None
        else:
            self.expander = None

        # Initialize OCR Text Search Engine
        if getattr(config, "ENABLE_OCR_SEARCH", True):
            try:
                self.text_search = TextSearchEngine(ocr_parquet_path=config.OCR_PARQUET_PATH)
            except Exception as e:
                logger.warning(f"Could not initialize TextSearchEngine: {e}")
                self.text_search = None
        else:
            self.text_search = None

        # VLM reranking is opt-in (--vlm or AIC_ENABLE_VLM_RERANK=true); otherwise a stray
        # rerank request must not load a second model onto the GPU mid-session.
        self.vlm_reranker = None
        if vlm_model or getattr(config, "ENABLE_VLM_RERANK", False):
            chosen_vlm = resolve_vlm_model(vlm_model or getattr(config, "VLM_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct"))
            try:
                self.vlm_reranker = VLMReranker(
                    model_id=chosen_vlm,
                    device=self.device,
                    media_base="http://localhost:8007",
                    load_mode="4bit"
                )
                logger.info(f"Using VLM Reranker: {chosen_vlm}")
            except Exception as e:
                logger.warning(f"Could not initialize VLMReranker: {e}")
        else:
            logger.info("VLM Reranker disabled (pass --vlm or set AIC_ENABLE_VLM_RERANK=true to enable).")

        # Cache of latest results for pagination
        self.last_results: List[Dict[str, Any]] = []
        self.asr_search = ASRSearchEngine(Path(os.getenv('AIC_ASR_PATH', str(REPO_ROOT / 'indexes/asr_segments.parquet'))))

        logger.info("Service initialized successfully.")

    def format_results(self, candidates: List[Dict[str, Any]], limit: int = 1000) -> List[Dict[str, Any]]:
        """Format candidate dictionary to Milvus-compatible JSON structure expected by frontend."""
        formatted = []
        for idx, cand in enumerate(candidates[:limit]):
            v_id = str(cand.get("video_id") or cand.get("video", ""))
            k_name = str(cand.get("keyframe_name") or cand.get("frame_id", ""))
            pts_time = float(cand.get("pts_time", 0.0))
            score = normalized_score(cand)
            f_idx = int(cand.get("faiss_idx", idx))

            entity_payload: Dict[str, Any] = {
                "video": v_id,
                "frame_id": k_name,
                "keyframe_name": k_name,
                "original_frame_id": int(cand["frame_id"]) if cand.get("frame_id") is not None else None,
                "time": pts_time,
                "path": f"keyframes/{v_id}/{k_name}.jpg"
            }
            if "ocr_match" in cand:
                entity_payload["ocr_match"] = cand["ocr_match"]
            if "asr_match" in cand:
                entity_payload["asr_match"] = cand["asr_match"]
            if "vlm_score" in cand:
                entity_payload["vlm_score"] = cand["vlm_score"]
            if "vlm_verified" in cand:
                entity_payload["vlm_verified"] = cand["vlm_verified"]

            formatted.append({
                "id": f_idx,
                "distance": score,
                "score": score,
                "score_space": "unit",
                "entity": entity_payload
            })
        return formatted

    def decode_base64_image(self, data_url_or_b64: str) -> Image.Image:
        """Decode base64 image data URL to PIL Image."""
        if "," in data_url_or_b64:
            data_url_or_b64 = data_url_or_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(data_url_or_b64)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")

    def encode_query_variants(self, query: str) -> Tuple[np.ndarray, List[str]]:
        """Encode the faithful primary translation and its supporting variants in one batch."""
        clean_q = query.strip()
        if not clean_q:
            return np.empty((1, config.CLIP_DIM), dtype=np.float32), []

        if not hasattr(self, "query_preparations"):
            self.query_preparations = {}
        cached = self.query_preparations.get(clean_q)
        # "original" means translation failed (or changed nothing), so try again.
        if cached is None or cached["source"] == "original":
            plan = prepare_english(clean_q, self.expander)
            plan = prepare_chunks(plan, self.encoder, config.EXPANSION_WEIGHTS)
            if len(self.query_preparations) >= 256:
                self.query_preparations.pop(next(iter(self.query_preparations)))
            self.query_preparations[clean_q] = plan
        plan = self.query_preparations[clean_q]
        logger.info("[Query preparation] source=%s input=%r encoded=%r tokens=%s warnings=%s",
                    plan["source"], clean_q, plan["chunks"], plan["token_counts"], plan["warnings"])
        return self.encoder.encode_text_batch(plan["chunks"]), plan["chunks"]

    def encode_and_expand_query(self, query: str) -> Tuple[np.ndarray, List[str]]:
        """One vector for image blending: the faithful primary query, without paraphrases."""
        vecs, variations = self.encode_query_variants(query)
        count = self.query_preparations[query.strip()]["primary_chunks"]
        if count <= 1:
            return vecs[:1], variations
        # A long primary query was split to fit the encoder; average all of its parts.
        merged = vecs[:count].mean(axis=0, keepdims=True)
        return merged / (np.linalg.norm(merged) + 1e-8), variations

    def retrieve_text(self, query: str, top_k: int = 1000) -> List[Dict[str, Any]]:
        vecs, variations = self.encode_query_variants(query)
        if not variations:
            return []
        rankings = self.retriever.search_batch(vecs, top_k=top_k)
        return weighted_rrf(rankings, self.query_preparations[query.strip()]["weights"],
                            config.RRF_RANK_CONSTANT)[:top_k]

    @staticmethod
    def _manual_ocr_keywords(ocr_text: str) -> List[str]:
        # Commas separate alternatives; keep phrases intact and ignore empty/duplicate entries.
        return list(dict.fromkeys(part.strip().casefold() for part in ocr_text.split(",") if part.strip()))

    def apply_ocr_boost(self, candidates: List[Dict[str, Any]], query: str, ocr_text: str = "") -> List[Dict[str, Any]]:
        """Boost candidate scores if deterministic OCR entities match."""
        if not getattr(config, "ENABLE_OCR_SEARCH", True) or self.text_search is None:
            return candidates

        manual_text = ocr_text.strip()
        if manual_text:
            ocr_kws = self._manual_ocr_keywords(manual_text)
        elif getattr(config, "AUTO_OCR_EXTRACTION", False):
            ocr_kws = self.text_search.extract_deterministic_keywords(query)
        else:
            ocr_kws = []
        if not ocr_kws:
            return candidates

        ocr_matches = self.text_search.search_candidates(ocr_kws, boost_score=config.OCR_BOOST_WEIGHT)
        timed_matches: Dict[str, List[Tuple[float, Dict[str, Any]]]] = {}
        for (video, _), info in ocr_matches.items():
            if info.get("pts_time") is not None:
                timed_matches.setdefault(video, []).append((float(info["pts_time"]), info))
        boost_count = 0
        for c in candidates:
            base_score = normalized_score(c)
            c["score"] = base_score / (1.0 + max(0.0, config.OCR_BOOST_WEIGHT))
            c["score_space"] = "unit"
            v_id = c.get("video_id", "")
            k_name = str(c.get("keyframe_name") or c.get("frame_id", ""))
            key = (v_id, k_name)
            match_info = ocr_matches.get(key)
            if match_info is None and c.get("pts_time") is not None:
                gap, nearest = min(
                    ((abs(time_ - float(c["pts_time"])), info) for time_, info in timed_matches.get(v_id, ())),
                    key=lambda pair: pair[0], default=(float("inf"), None),
                )
                if gap <= config.OCR_MATCH_WINDOW:
                    match_info = nearest
            if match_info is not None:
                c["score"] = (base_score + max(0.0, config.OCR_BOOST_WEIGHT)) / (1.0 + max(0.0, config.OCR_BOOST_WEIGHT))
                c["ocr_match"] = match_info["matched_keyword"]
                boost_count += 1

        if boost_count > 0:
            logger.info(f"[OCR Boost] Boosted {boost_count} candidate frames for keywords: {ocr_kws}")
            candidates.sort(key=lambda x: -float(x.get("score", 0.0)))

        return candidates

    def _retrieve_single_query(self, query: str, top_k: int = 1000, ocr_text: str = "") -> List[Dict[str, Any]]:
        """Retrieve single-query candidates with bounded temporal neighborhood support and optional OCR."""
        candidates = self.retrieve_text(query, top_k=top_k)
        candidates = temporal_neighborhood_boost(
            candidates,
            window_seconds=getattr(config, "TEMPORAL_NEIGHBOR_WINDOW", 6.0),
            neighbor_weight=getattr(config, "TEMPORAL_NEIGHBOR_WEIGHT", 0.25),
            max_neighbors=getattr(config, "TEMPORAL_NEIGHBOR_MAX_COUNT", 2),
        )
        candidates = self.apply_ocr_boost(candidates, query, ocr_text)
        return self.format_results(candidates, limit=top_k)

    def asr_only_search(self, asr_text: str, ocr_text: str = "", top_k: int = 1000) -> Tuple[List[Dict[str, Any]], str]:
        """Search by speech alone: the first keyframe of every matching transcript segment."""
        hits, warning = self.asr_search.search(asr_text)
        if warning:
            return [], warning
        rows: List[Dict[str, Any]] = []
        if hits:
            self.retriever.require_loaded()
            segments = pl.DataFrame(hits).with_row_index("order").sort("start")
            frames = self.retriever.meta_df.filter(
                pl.col("video_id").is_in(segments["video_id"].unique().implode())
            ).sort("pts_time")
            rows = (
                segments.join_asof(frames, left_on="start", right_on="pts_time", by="video_id",
                                   strategy="forward", check_sortedness=False)
                .filter(pl.col("pts_time") < pl.col("end"))
                .sort("order")
                .unique("faiss_idx", keep="first", maintain_order=True)
                .head(top_k)
                .to_dicts()
            )
        if not rows:
            return [], "Không có đoạn thoại nào khớp ASR."
        # Rank-based scores keep the transcript order and match what the UI shows elsewhere.
        results = weighted_rrf([rows], [1.0], config.RRF_RANK_CONSTANT)
        for row in results:
            row["asr_match"] = {key: row[key] for key in ("keyword", "text", "start", "end")}
        if ocr_text.strip():
            results = self.apply_ocr_boost(results, "", ocr_text)
        return self.format_results(results, limit=top_k), ""

    def ocr_only_search(self, ocr_text: str, top_k: int = 1000) -> Tuple[List[Dict[str, Any]], str]:
        """Search by on-screen text alone: one frame per run of matching keyframes."""
        if self.text_search is None:
            return [], "Tìm OCR đang tắt."
        hits, warning = self.text_search.search(self._manual_ocr_keywords(ocr_text))
        if warning:
            return [], warning
        rows: List[Dict[str, Any]] = []
        if hits:
            self.retriever.require_loaded()
            rows = (
                pl.DataFrame(hits).select("video_id", "keyframe_name", "keyword")
                .join(self.retriever.meta_df, on=["video_id", "keyframe_name"], maintain_order="left")
                .head(top_k)
                .to_dicts()
            )
        if not rows:
            return [], "Không có chữ trên hình khớp OCR."
        results = weighted_rrf([rows], [1.0], config.RRF_RANK_CONSTANT)
        for row in results:
            row["ocr_match"] = row["keyword"]
        return self.format_results(results, limit=top_k), ""

    def _populate_missing_temporal_r2(
        self,
        r1: List[Dict[str, Any]],
        r2_by_vid: Dict[str, List[Dict[str, Any]]],
        second_query: str,
        max_gap_seconds: float,
    ) -> None:
        """Search Event 2 inside top Event 1 videos that missed global top-K."""
        search_in_video_batch = getattr(self.retriever, "search_in_video_batch", None)
        encode_variants = getattr(self, "encode_query_variants", None)
        if not callable(search_in_video_batch) or not callable(encode_variants):
            return
        video_budget = max(0, int(getattr(config, "TEMPORAL_LOCAL_VIDEO_BUDGET", 40)))
        if video_budget == 0:
            return

        r1_times_by_vid: Dict[str, List[float]] = {}
        candidate_vids: List[str] = []
        for item in r1:
            vid = item.get("video_id", "")
            if not vid:
                continue
            if vid not in r1_times_by_vid:
                if len(candidate_vids) >= video_budget:
                    continue
                r1_times_by_vid[vid] = []
                candidate_vids.append(vid)
            r1_times_by_vid[vid].append(float(item.get("pts_time") or 0.0))

        missing_vids = [
            vid for vid in candidate_vids
            if not any(
                0 < float(target.get("pts_time") or 0.0) - t1 <= max_gap_seconds
                for t1 in r1_times_by_vid[vid]
                for target in r2_by_vid.get(vid, ())
            )
        ]
        if not missing_vids:
            return

        vecs2, variations = encode_variants(second_query)
        if not variations:
            return
        weights2 = getattr(self, "query_preparations", {}).get(second_query.strip(), {}).get("weights")
        if not weights2:
            weights2 = getattr(config, "EXPANSION_WEIGHTS", [1.0])
        frame_budget = max(1, int(getattr(config, "TEMPORAL_LOCAL_FRAME_BUDGET", 1000)))
        local_scale = float(getattr(config, "TEMPORAL_LOCAL_R2_SCALE", 0.40))

        for vid in missing_vids:
            per_variant = search_in_video_batch(vecs2, video_id=vid, top_k=frame_budget)
            scored = score_local_video_frames(per_variant, weights2, scale=local_scale)
            if scored:
                r2_by_vid.setdefault(vid, []).extend(scored)

    def process_temporal_query(
        self,
        first_query: str,
        second_query: str = "",
        top_k: int = 1000,
        ocr_text: str = ""
    ) -> List[Dict[str, Any]]:
        """Execute single or sequential temporal search with proximity boosting."""
        if not second_query.strip():
            return self._retrieve_single_query(first_query, top_k=top_k, ocr_text=ocr_text)

        # Temporal Query: expand and encode both events
        r1 = self.retrieve_text(first_query, top_k=max(top_k * 2, 2000))
        r2 = self.retrieve_text(second_query, top_k=max(top_k * 2, 2000))

        # Group second query candidates by video_id
        r2_by_vid: Dict[str, List[Dict[str, Any]]] = {}
        for item in r2:
            vid = item.get("video_id", "")
            r2_by_vid.setdefault(vid, []).append(item)

        # Score boost for chronological temporal proximity (event 2 follows event 1 in same video)
        MAX_GAP_SECONDS = 50.0  # seconds, because videos are 25, 26 or 30 fps

        # Rescue r1 candidate videos that missed global r2 top-K via local in-video search.
        self._populate_missing_temporal_r2(r1, r2_by_vid, second_query, MAX_GAP_SECONDS)

        boosted: List[Dict[str, Any]] = []

        for item in r1:
            item_copy = dict(item)
            vid = item_copy.get("video_id", "")
            time1 = float(item_copy.get("pts_time") or 0.0)
            base_score = float(item_copy.get("score", 0.0))

            max_boost = 0.0
            if vid in r2_by_vid:
                for target in r2_by_vid[vid]:
                    gap = float(target.get("pts_time") or 0.0) - time1
                    if 0 < gap <= MAX_GAP_SECONDS:
                        target_score = float(target.get("score", 0.0))
                        boost = target_score * (MAX_GAP_SECONDS - gap) / MAX_GAP_SECONDS
                        if boost > max_boost:
                            max_boost = boost

            item_copy["score"] = (base_score + max_boost) / 2.0
            boosted.append(item_copy)

        boosted.sort(key=lambda x: -float(x.get("score", 0.0)))
        if ocr_text.strip():
            boosted = self.apply_ocr_boost(boosted, "", ocr_text)
        return self.format_results(boosted, limit=top_k)

    def process_segment_query(self, queries: List[str], top_k: int = 1000, ocr_text: str = "") -> Optional[List[Dict[str, Any]]]:
        """Rank frames of hint 1 by how well the later hints appear shortly after them.

        Scores every frame for every hint (no top-K cut). Returns None when the index
        cannot be scored densely, so the caller keeps the chained search.
        """
        dense = self.retriever.dense_view()
        if dense is None:
            return None
        _, video_codes, times = dense
        vectors, weights = [], []
        for query in queries:
            vecs, variations = self.encode_query_variants(query)
            if not variations:
                return None
            vectors.append(vecs)
            weights.append(self.query_preparations[query.strip()]["weights"])
        scores = self.retriever.dense_scores(np.concatenate(vectors))
        events, start = [], 0
        for vecs, branch_weights in zip(vectors, weights):
            events.append(event_scores(scores[start:start + len(vecs)], branch_weights))
            start += len(vecs)
        total = segment_totals(events, video_codes, times,
                               forward=config.SEGMENT_WINDOW_FORWARD, back=config.SEGMENT_WINDOW_BACK,
                               later_weight=config.SEGMENT_LATER_WEIGHT)
        best = top_indices(total, top_k)
        rows = self.retriever.meta_df[best.tolist()].to_dicts()
        k = config.RRF_RANK_CONSTANT
        for rank, (row, index) in enumerate(zip(rows, best), 1):
            # Same rank-based 0–1 scale as single-query search, so OCR/ASR boosts weigh the same.
            row.update(score=(k + 1) / (k + rank), score_space="unit", segment_score=float(total[index]))
        if ocr_text.strip():
            rows = self.apply_ocr_boost(rows, "", ocr_text)
        return self.format_results(rows, limit=top_k)

    def process_multi_event_query(
        self,
        queries: List[str],
        top_k: int = 1000,
        ocr_text: str = "",
        segment_scoring: bool = False,
    ) -> List[Dict[str, Any]]:
        """Execute single or sequential temporal search across arbitrary N events (TRAKE)."""
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries:
            return []

        if len(clean_queries) == 1:
            return self._retrieve_single_query(clean_queries[0], top_k=top_k, ocr_text=ocr_text)

        if segment_scoring:
            results = self.process_segment_query(clean_queries, top_k=top_k, ocr_text=ocr_text)
            if results is not None:
                return results

        if len(clean_queries) == 2:
            return self.process_temporal_query(clean_queries[0], clean_queries[1], top_k=top_k, ocr_text=ocr_text)

        # For N >= 3 events (TRAKE chained temporal matching)
        event_results = []
        for q in clean_queries:
            res = self.retrieve_text(q, top_k=max(top_k * 2, 2000))
            event_results.append(res)

        # Group subsequent events by video_id
        event_by_vid: List[Dict[str, List[Dict[str, Any]]]] = []
        for res in event_results[1:]:
            by_vid: Dict[str, List[Dict[str, Any]]] = {}
            for item in res:
                vid = item.get("video_id", "")
                by_vid.setdefault(vid, []).append(item)
            event_by_vid.append(by_vid)

        MAX_GAP_SECONDS = 60.0
        boosted: List[Dict[str, Any]] = []

        for item in event_results[0]:
            item_copy = dict(item)
            vid = item_copy.get("video_id", "")
            current_time = float(item_copy.get("pts_time") or 0.0)
            base_score = float(item_copy.get("score", 0.0))

            total_boost = 0.0
            matched_events = 1

            for by_vid in event_by_vid:
                if vid not in by_vid:
                    break

                best_sub_boost = 0.0
                next_time = None
                for target in by_vid[vid]:
                    t2 = float(target.get("pts_time") or 0.0)
                    gap = t2 - current_time
                    if 0 < gap <= MAX_GAP_SECONDS:
                        target_score = float(target.get("score", 0.0))
                        boost = target_score * (MAX_GAP_SECONDS - gap) / MAX_GAP_SECONDS
                        if boost > best_sub_boost:
                            best_sub_boost = boost
                            next_time = t2

                if next_time is not None:
                    matched_events += 1
                    total_boost += best_sub_boost
                    current_time = next_time
                else:
                    break

            seq_ratio = matched_events / len(clean_queries)
            item_copy["score"] = (base_score + total_boost) * seq_ratio / len(clean_queries)
            boosted.append(item_copy)

        boosted.sort(key=lambda x: -float(x.get("score", 0.0)))
        if ocr_text.strip():
            boosted = self.apply_ocr_boost(boosted, "", ocr_text)
        return self.format_results(boosted, limit=top_k)

    def similarity_search_by_id(self, faiss_idx: int, top_k: int = 1000) -> List[Dict[str, Any]]:
        """Visual similarity search by reconstructing embedding from FAISS index."""
        if self.retriever.index is None:
            raise HTTPException(status_code=500, detail="FAISS index not loaded")

        if faiss_idx < 0 or faiss_idx >= self.retriever.index.ntotal:
            raise HTTPException(status_code=400, detail=f"Index {faiss_idx} out of range (0-{self.retriever.index.ntotal})")

        # Reconstruct normalized vector from FAISS IndexFlatIP
        vec = self.retriever.index.reconstruct(int(faiss_idx)).reshape(1, -1)
        results = self.retriever.search(vec, top_k=top_k)
        return self.format_results(results, limit=top_k)

    def mixed_search(self, image_b64: Optional[str], text: Optional[str], top_k: int = 1000, ocr_text: str = "") -> List[Dict[str, Any]]:
        """Multi-modal search blending image vector and text vector."""
        vecs = []
        if text and text.strip():
            t_vec, _ = self.encode_and_expand_query(text.strip())
            vecs.append(t_vec[0])

        if image_b64:
            pil_img = self.decode_base64_image(image_b64)
            vecs.append(self.encoder.encode_image(pil_img))

        if not vecs:
            return []

        if len(vecs) == 1:
            query_vec = vecs[0].reshape(1, -1)
        else:
            blended = config.MIXED_TEXT_WEIGHT * vecs[0] + config.MIXED_IMAGE_WEIGHT * vecs[1]
            norm = np.linalg.norm(blended)
            query_vec = (blended / (norm + 1e-8)).astype(np.float32).reshape(1, -1)

        # Rank-based scores, as in text search: raw cosines are so close together
        # that any OCR/ASR boost would override the visual order.
        results = weighted_rrf([self.retriever.search(query_vec, top_k=top_k)], [1.0], config.RRF_RANK_CONSTANT)
        if ocr_text.strip():
            results = self.apply_ocr_boost(results, "", ocr_text)
        return self.format_results(results, limit=top_k)

    def double_image_search(self, img1_b64: str, img2_b64: str, top_k: int = 1000) -> List[Dict[str, Any]]:
        """Search blending two query images."""
        v1 = self.encoder.encode_image(self.decode_base64_image(img1_b64))
        v2 = self.encoder.encode_image(self.decode_base64_image(img2_b64))
        blended = 0.5 * v1 + 0.5 * v2
        norm = np.linalg.norm(blended)
        query_vec = (blended / (norm + 1e-8)).astype(np.float32).reshape(1, -1)

        results = self.retriever.search(query_vec, top_k=top_k)
        return self.format_results(results, limit=top_k)

    def group_search_by_id(self, faiss_idx: int) -> List[Dict[str, Any]]:
        """Retrieve all keyframes of the video belonging to the specified faiss_idx."""
        if self.retriever.meta_df is None:
            return []

        row = self.retriever.meta_df.row(int(faiss_idx), named=True)
        video_id = row.get("video_id", "")
        if not video_id:
            return []

        vid_df = self.retriever.meta_df.filter(pl.col("video_id") == video_id).sort("pts_time")
        candidates = vid_df.to_dicts()
        for cand in candidates:
            cand["score"] = 1.0
        return self.format_results(candidates, limit=len(candidates))


def format_support_query(queries: List[str]) -> str:
    """Combine active event queries so SLM support extraction sees all temporal events."""
    clean = [q.strip() for q in queries if q and q.strip()]
    if len(clean) <= 1:
        return clean[0] if clean else ""
    return "\n".join(f"Event {i + 1}: {q}" for i, q in enumerate(clean))


def resolve_support_inputs(
    service: "SearchService",
    anchor_query: str,
    ocr_text: str,
    asr_text: str,
    auto_ocr: bool,
    auto_asr: bool,
) -> Dict[str, Any]:
    """Keep manual OCR/ASR inputs authoritative; invoke SLM only for ticked empty fields."""
    manual_ocr = ocr_text.strip()
    manual_asr = asr_text.strip()
    need_slm_ocr = bool(auto_ocr) and not manual_ocr
    need_slm_asr = bool(auto_asr) and not manual_asr

    slm_ocr: List[str] = []
    slm_asr: List[str] = []
    if (need_slm_ocr or need_slm_asr) and anchor_query.strip() and service.expander is not None:
        suggested = service.expander.suggest_support_keywords(
            anchor_query, need_ocr=need_slm_ocr, need_asr=need_slm_asr
        )
        slm_ocr = list(suggested.get("ocr") or [])
        slm_asr = list(suggested.get("asr") or [])

    effective_ocr = manual_ocr or ", ".join(slm_ocr)
    effective_asr = manual_asr or ", ".join(slm_asr)
    return {
        "effective_ocr": effective_ocr,
        "effective_asr": effective_asr,
        "slm_ocr": slm_ocr,
        "slm_asr": slm_asr,
        "ocr_mode": "manual" if manual_ocr else ("slm" if need_slm_ocr else "off"),
        "asr_mode": "manual" if manual_asr else ("slm" if need_slm_asr else "off"),
    }


def apply_asr_with_mode(
    service: "SearchService",
    results: List[Dict[str, Any]],
    effective_asr: str,
    asr_mode: str,
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Avoid surfacing red error alerts when SLM-guessed ASR merely misses dialogue."""
    results, asr_message = service.asr_search.boost(results, effective_asr)
    if asr_mode == "slm" and asr_message == "Không có frame ứng viên khớp ASR; giữ nguyên thứ hạng.":
        return results, "", asr_message
    return results, asr_message, ""


# ==============================================================================
# FastAPI Application Factory
# ==============================================================================

def create_app(llm_model: Optional[str] = None, vlm_model: Optional[str] = None) -> FastAPI:
    app = FastAPI(
        title="AIC-HCMC-26 AI Retrieval Service",
        description="Unified local FastAPI server powered by RTX 4060 GPU and FAISS",
        version="2.0.0"
    )

    # Enable CORS for local web interfaces & dev origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Enable GZip for large JSON result payloads
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # Initialize Service EXACTLY ONCE with chosen models
    service = SearchService(llm_model=llm_model, vlm_model=vlm_model)

    @app.exception_handler(QueryPreparationError)
    async def query_preparation_error(request: Request, error: QueryPreparationError):
        return JSONResponse(status_code=422, content={"detail": str(error)})

    # Active websocket tracking
    active_websockets: List[WebSocket] = []

    # --------------------------------------------------------------------------
    # REST Endpoints
    # --------------------------------------------------------------------------

    @app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "device": service.device,
            "total_vectors": int(service.retriever.index.ntotal) if service.retriever.index else 0,
            "metadata_rows": int(service.retriever.meta_df.height) if service.retriever.meta_df is not None else 0
        }

    @app.get("/config")
    async def get_config():
        return {
            "clip_model": config.CLIP_MODEL_NAME,
            "clip_dim": config.CLIP_DIM,
            "device": service.device,
            "faiss_index_path": str(config.FAISS_INDEX_PATH),
            "metadata_path": str(config.METADATA_PATH),
            "objects_path": str(config.OBJECTS_PATH)
        }

    @app.get("/frame-mapping/{video_id}", response_class=PlainTextResponse)
    async def frame_mapping(video_id: str):
        # Serve the same authoritative timestamps as search results. Fetching
        # CSV directly from the media port requires CORS on that separate server.
        metadata = service.retriever.meta_df
        if metadata is None:
            raise HTTPException(status_code=503, detail="Metadata not loaded")
        rows = metadata.filter(pl.col("video_id") == video_id).sort("pts_time")
        if rows.is_empty():
            raise HTTPException(status_code=404, detail="Video not found in metadata")
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["n", "pts_time", "frame_idx"])
        for row in rows.iter_rows(named=True):
            writer.writerow([row.get("keyframe_name", ""), row.get("pts_time"), row.get("frame_id")])
        return output.getvalue()

    @app.post("/TextQuery")
    async def text_query_endpoint(request: Request):
        try:
            body = await request.body()
            data = json.loads(body.decode("utf-8"))
            queries = data.get("queries")
            if not queries:
                first_query = data.get("First_query", "")
                next_query = data.get("Next_query", "")
                queries = [q for q in [first_query, next_query] if q and q.strip()]

            ocr_text = data.get("ocr_text", "")
            if not isinstance(ocr_text, str):
                raise HTTPException(status_code=422, detail="ocr_text must be a string")
            asr_text = data.get('asr_text', '')
            if not isinstance(asr_text, str):
                raise HTTPException(status_code=422, detail='asr_text must be a string')

            # No description: search the transcript (OCR only boosts it), or else the on-screen text.
            if (asr_text.strip() or ocr_text.strip()) and not any(q and q.strip() for q in queries):
                asr_warning = ocr_warning = ""
                if asr_text.strip():
                    results, asr_warning = service.asr_only_search(asr_text, ocr_text)
                else:
                    results, ocr_warning = service.ocr_only_search(ocr_text)
                service.last_results = results
                return {
                    "kq": results,
                    "fquery": "",
                    "nquery": "",
                    "queries": [],
                    "asr_warning": asr_warning,
                    "ocr_warning": ocr_warning,
                    "ocr_mode": "manual" if ocr_text.strip() else "off",
                    "asr_mode": "manual" if asr_text.strip() else "off",
                    "total_results": len(results)
                }

            if not queries:
                return {
                    "kq": [],
                    "fquery": "",
                    "nquery": "",
                    "queries": [],
                    "total_results": 0
                }

            auto_ocr = bool(data.get("auto_ocr", False))
            auto_asr = bool(data.get("auto_asr", False))

            support = resolve_support_inputs(service, format_support_query(queries), ocr_text, asr_text, auto_ocr, auto_asr)
            segment_scoring = bool(data.get("segment_scoring", config.SEGMENT_SCORING))
            results = service.process_multi_event_query(
                queries, ocr_text=support["effective_ocr"], segment_scoring=segment_scoring)
            results, asr_warning, asr_notice = apply_asr_with_mode(
                service, results, support["effective_asr"], support["asr_mode"]
            )
            if bool(data.get("group_segments", config.GROUP_SEGMENTS)):
                results = group_by_segment(results, config.SEGMENT_GROUP_GAP, config.SEGMENT_MAX_PER_VIDEO)

            # Optional VLM Reranking on Top-K if requested
            if (data.get("vlm_rerank", False) or getattr(config, "ENABLE_VLM_RERANK", False)) and service.vlm_reranker is not None:
                if queries:
                    results = service.vlm_reranker.rerank_candidates(
                        results,
                        query=queries[0],
                        top_n=config.VLM_RERANK_TOP_K,
                        vlm_weight=config.VLM_RERANK_WEIGHT,
                        diversity_index=service.retriever.index,
                        diversity_pool=config.VLM_DIVERSITY_POOL,
                        diversity_similarity=config.VLM_DIVERSITY_SIMILARITY,
                        diversity_seconds=config.VLM_DIVERSITY_SECONDS,
                        image_workers=config.VLM_IMAGE_WORKERS,
                    )

            service.last_results = results

            preparations = [getattr(service, "query_preparations", {}).get(q.strip(), {}) for q in queries if q.strip()]
            expanded_info = [plan.get("chunks", []) for plan in preparations]
            return {
                "kq": results,
                "fquery": queries[0] if len(queries) > 0 else "",
                "nquery": queries[1] if len(queries) > 1 else "",
                "queries": queries,
                "expanded": expanded_info,
                "query_preparation": preparations,
                "asr_warning": asr_warning,
                "asr_notice": asr_notice,
                "slm_ocr": support["slm_ocr"],
                "slm_asr": support["slm_asr"],
                "ocr_mode": support["ocr_mode"],
                "asr_mode": support["asr_mode"],
                "total_results": len(results)
            }
        except (HTTPException, QueryPreparationError):
            raise
        except Exception as e:
            logger.error(f"Error in /TextQuery: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/rerank")
    async def rerank_endpoint(request: Request):
        """Rerank top candidates using Qwen2-VL-7B (4-bit)."""
        try:
            body = await request.body()
            data = json.loads(body.decode("utf-8")) if body else {}
            query = data.get("query", "")
            candidates = data.get("candidates")
            top_n = int(data.get("top_n", config.VLM_RERANK_TOP_K))

            if candidates is None:
                candidates = service.last_results

            if not query and service.expander and service.expander.cache:
                query = list(service.expander.cache.keys())[-1]

            if not candidates or not query:
                return {"kq": candidates or [], "status": "no_candidates_or_query"}

            if service.vlm_reranker is None:
                return {"kq": candidates, "status": "vlm_not_configured"}

            reranked = service.vlm_reranker.rerank_candidates(
                candidates=candidates,
                query=query,
                top_n=top_n,
                vlm_weight=config.VLM_RERANK_WEIGHT,
                diversity_index=service.retriever.index,
                diversity_pool=config.VLM_DIVERSITY_POOL,
                diversity_similarity=config.VLM_DIVERSITY_SIMILARITY,
                diversity_seconds=config.VLM_DIVERSITY_SECONDS,
                image_workers=config.VLM_IMAGE_WORKERS,
            )
            service.last_results = reranked
            return {
                "kq": reranked,
                "status": "success",
                "reranked_count": sum(bool(c.get("vlm_selected")) for c in reranked)
            }
        except Exception as e:
            logger.error(f"Error in /rerank: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/similarity_search")
    async def similarity_search_endpoint(request: Request):
        try:
            body = await request.body()
            data = json.loads(body.decode("utf-8"))
            vector_input = data.get("vector")

            if isinstance(vector_input, int) or (isinstance(vector_input, str) and vector_input.isdigit()):
                faiss_idx = int(vector_input)
                results = service.similarity_search_by_id(faiss_idx)
            else:
                # Direct vector search if an array was provided
                query_vec = np.array(vector_input, dtype=np.float32).reshape(1, -1)
                res = service.retriever.search(query_vec, top_k=1000)
                results = service.format_results(res)

            service.last_results = results
            return {"kq": results, "total_results": len(results)}
        except Exception as e:
            logger.error(f"Error in /similarity_search: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/mixed_query")
    async def mixed_query_endpoint(req: MixedQueryRequest):
        try:
            support = resolve_support_inputs(
                service, req.text or "", req.ocr_text, req.asr_text, req.auto_ocr, req.auto_asr
            )
            results = service.mixed_search(req.image, req.text, ocr_text=support["effective_ocr"])
            results, asr_warning, asr_notice = apply_asr_with_mode(
                service, results, support["effective_asr"], support["asr_mode"]
            )
            service.last_results = results
            return {
                "kq": results,
                "total_results": len(results),
                "asr_warning": asr_warning,
                "asr_notice": asr_notice,
                "slm_ocr": support["slm_ocr"],
                "slm_asr": support["slm_asr"],
                "ocr_mode": support["ocr_mode"],
                "asr_mode": support["asr_mode"],
            }
        except Exception as e:
            logger.error(f"Error in /mixed_query: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/double_image_query")
    async def double_image_query_endpoint(req: DoubleImageQueryRequest):
        try:
            if not req.firstImage or not req.secondImage:
                raise HTTPException(status_code=400, detail="Both images required")
            results = service.double_image_search(req.firstImage, req.secondImage)
            service.last_results = results
            return {"kq": results, "total_results": len(results)}
        except Exception as e:
            logger.error(f"Error in /double_image_query: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    # --------------------------------------------------------------------------
    # WebSocket Endpoints matching Baseline Frontend Contracts
    # --------------------------------------------------------------------------

    @app.websocket("/ws")
    async def main_websocket(websocket: WebSocket):
        await websocket.accept()
        active_websockets.append(websocket)
        logger.info("[WebSocket] Main client connected")
        try:
            while True:
                data = await websocket.receive_json()
                msg_type = data.get("type", "")

                if msg_type == "multi_query":
                    queries = data.get("queries", [])
                    text_queries = [q.get("content", "") for q in queries if q.get("type") == "text" and q.get("content")]
                    image_queries = [q.get("content", "") for q in queries if q.get("type") == "image" and q.get("content")]

                    if image_queries and text_queries:
                        results = service.mixed_search(image_queries[0], text_queries[0])
                    elif image_queries and len(image_queries) >= 2:
                        results = service.double_image_search(image_queries[0], image_queries[1])
                    elif image_queries:
                        results = service.mixed_search(image_queries[0], None)
                    elif len(text_queries) >= 2:
                        results = service.process_temporal_query(text_queries[0], text_queries[1])
                    elif text_queries:
                        results = service.process_temporal_query(text_queries[0], "")
                    else:
                        results = []

                    service.last_results = results
                    await websocket.send_json({"kq": results})

                elif msg_type == "text_query":
                    f_q = data.get("firstQuery", "")
                    s_q = data.get("secondQuery", "")
                    results = service.process_temporal_query(f_q, s_q)
                    service.last_results = results
                    await websocket.send_json({"kq": results})

        except WebSocketDisconnect:
            logger.info("[WebSocket] Main client disconnected")
        except Exception as e:
            logger.error(f"[WebSocket] Error: {e}", exc_info=True)
        finally:
            if websocket in active_websockets:
                active_websockets.remove(websocket)

    @app.websocket("/ws/similarity_search")
    async def similarity_websocket(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_json()
                vector_id = data.get("vector")
                if vector_id is not None:
                    results = service.similarity_search_by_id(int(vector_id))
                    service.last_results = results
                    await websocket.send_json({"kq": results})
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.error(f"[WebSocket Similarity] Error: {e}")

    @app.websocket("/ws/filter_query")
    async def filter_websocket(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_json()
                text_queries = data.get("textQueries", [])
                filters = data.get("filters", [])

                query_text = ""
                for item in text_queries:
                    content = item.get("content", "") if isinstance(item, dict) else str(item)
                    if content:
                        query_text = content
                        break

                required_labels = []
                for filter_group in filters:
                    if isinstance(filter_group, list):
                        for f in filter_group:
                            name = f.get("name", "").strip()
                            if name:
                                required_labels.append(name)

                # Execute search
                candidates = service.kis_task.execute(query_text or "scene", top_k=2000)
                if required_labels and service.object_filter:
                    candidates = service.object_filter.matching_candidates(candidates, required_labels)

                results = service.format_results(candidates, limit=1000)
                service.last_results = results
                await websocket.send_json({"kq": results})
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.error(f"[WebSocket Filter] Error: {e}")

    @app.websocket("/ws/group_search")
    async def group_search_websocket(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_json()
                image_id = data.get("imageId")
                if image_id is not None:
                    results = service.group_search_by_id(int(image_id))
                    await websocket.send_json({"kq": results})
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.error(f"[WebSocket GroupSearch] Error: {e}")

    @app.websocket("/ws/pagnition")
    async def pagination_websocket(websocket: WebSocket):
        await websocket.accept()
        PAGE_SIZE = 100
        try:
            while True:
                data = await websocket.receive_json()
                page = int(data.get("page", 0))
                start = page * PAGE_SIZE
                end = start + PAGE_SIZE
                page_results = service.last_results[start:end] if service.last_results else []
                await websocket.send_json({"kq": page_results, "page": page})
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.error(f"[WebSocket Pagination] Error: {e}")

    # Auxiliary websockets for UI feature compatibility
    @app.websocket("/ws/share_image")
    @app.websocket("/ws/share_query")
    @app.websocket("/ws/log")
    @app.websocket("/ws/alerts")
    async def auxiliary_websocket(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_text()
                await websocket.send_text(json.dumps({"status": "ok", "message": "ack"}))
        except WebSocketDisconnect:
            pass

    # --------------------------------------------------------------------------
    # Static UI Files Mounting
    # --------------------------------------------------------------------------
    frontend_dir = REPO_ROOT / "baseline" / "retrievalBaseline" / "frontend"
    if frontend_dir.exists():
        logger.info(f"Mounting baseline frontend at / from {frontend_dir}")
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


# ==============================================================================
# CLI Entrypoint
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIC 2026 Core Tech FastAPI Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8006, help="Port (default: 8006)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--llm", type=str, default=None, help="SLM: '4b' (Qwen3-4B-Instruct-2507), '3b' (Qwen2.5-3B), hoặc model ID. Mặc định theo AIC_LLM_MODEL/config (4B-Instruct).")
    parser.add_argument("--vlm", type=str, default=None, help="Bật VLM rerank với mô hình: '3b' (Qwen2.5-VL-3B), '2b' (Qwen2-VL-2B), '7b'. Mặc định: tắt.")
    args = parser.parse_args()

    chosen_llm = resolve_llm_model(args.llm)
    chosen_vlm = resolve_vlm_model(args.vlm) if args.vlm else None

    # Initialize app EXACTLY ONCE with the requested models
    app = create_app(llm_model=chosen_llm, vlm_model=chosen_vlm)
    logger.info(f"Starting server with SLM={chosen_llm}, VLM={chosen_vlm} on http://{args.host}:{args.port} ...")
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
else:
    # Only created when imported as an ASGI module (e.g. `uvicorn src.server:app`)
    app = create_app()

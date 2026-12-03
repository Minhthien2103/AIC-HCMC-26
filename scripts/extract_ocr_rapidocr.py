#!/usr/bin/env python3
"""Resumable GPU OCR extractor for every keyframe using RapidOCR (PP-OCRv5) + VieSVTR (vi/en).

Features:
- Processes all keyframes (`stride=1` by default) instead of skipping 3/4 of frames.
- Deduplicates static runs against an anchor frame (via local `faiss_siglip.index` before HTTP download,
  or via pixel diff) and copies anchor OCR results to every inherited static frame.
- Supports Vietnamese + English `ngocthua830/viesvtr` ONNX weights (`--rec-engine viesvtr`, default)
  or fast end-to-end `PP-OCRv5` ONNX (`--rec-engine rapidocr`).
- Safe interrupt/resume: atomic per-video JSON checkpoints, network-drop protection, `--max-hours`,
  prefetched downloads over HTTP Keep-Alive, and `--compile-only` anytime.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import inspect
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


class MediaConnectionError(RuntimeError):
    """Raised when media server downloads fail repeatedly (e.g. OpenVPN/SSH drop)."""


def select_anchor_frames(
    vectors: np.ndarray | None,
    threshold: float = 0.992,
    max_static_run: int = 12,
) -> list[int]:
    """Map each sorted frame index to the anchor frame index that owns its OCR result.

    Compares each frame against the current cluster anchor (never chaining t to t-1)
    to prevent slow camera pans from drifting while still propagating static shots.
    """
    if vectors is None:
        raise ValueError("vectors cannot be None")
    total = int(vectors.shape[0])
    if total == 0:
        return []
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = vectors.astype(np.float32, copy=False) / safe_norms

    owner_of = [0] * total
    anchor_idx = 0
    for idx in range(1, total):
        run_len = idx - anchor_idx
        sim = float(np.dot(unit[idx], unit[anchor_idx]))
        zero_vec = norms[idx, 0] <= 1e-12 or norms[anchor_idx, 0] <= 1e-12
        within_run = max_static_run <= 0 or run_len <= max_static_run
        if not zero_vec and within_run and sim >= threshold:
            owner_of[idx] = anchor_idx
        else:
            anchor_idx = idx
            owner_of[idx] = idx
    return owner_of


def is_pixel_static(
    gray_small: np.ndarray,
    anchor_gray: np.ndarray,
    mean_thresh: float = 2.0,
    patch_thresh: float = 8.0,
) -> bool:
    """Return True only if both global difference and worst local patch stay tiny."""
    diff = np.abs(gray_small.astype(np.float32) - anchor_gray.astype(np.float32))
    if float(diff.mean()) > mean_thresh:
        return False
    h, w = diff.shape
    rows = max(1, h // 4)
    cols = max(1, w // 4)
    cropped = diff[: rows * 4, : cols * 4].reshape(4, rows, 4, cols)
    patch_means = cropped.mean(axis=(1, 3))
    return float(patch_means.max()) <= patch_thresh


def propagate_video_records(
    video_id: str,
    frames: list[dict[str, Any]],
    owner_of: list[int],
    anchor_results: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build final OCR records for all frames of a video by inheriting from each frame's anchor."""
    records: list[dict[str, Any]] = []
    for idx, frame in enumerate(frames):
        anchor_idx = owner_of[idx]
        anchor_data = anchor_results.get(anchor_idx)
        if not anchor_data or not anchor_data.get("ocr_text"):
            continue
        record: dict[str, Any] = {
            "video_id": video_id,
            "keyframe_name": str(frame["keyframe_name"]),
            "frame_id": int(frame["frame_id"]),
            "pts_time": float(frame["pts_time"]),
            "ocr_text": str(anchor_data["ocr_text"]),
            "conf": float(anchor_data["conf"]),
        }
        if idx == anchor_idx:
            if "details" in anchor_data:
                record["details"] = anchor_data["details"]
        else:
            record["inherited_from"] = str(frames[anchor_idx]["keyframe_name"])
        records.append(record)
    return records


def warp_text_box(img: np.ndarray, box: Any) -> np.ndarray | None:
    """Perspective-crop a 4-point text box and upright vertical lines."""
    import cv2

    pts = np.asarray(box, dtype=np.float32)
    if pts.shape != (4, 2):
        return None
    w = int(round(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]))))
    h = int(round(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))))
    if w < 6 or h < 6:
        return None
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(
        img,
        matrix,
        (w, h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    if h >= w * 1.5:
        crop = np.rot90(crop, 1)
    return np.ascontiguousarray(crop)


def load_completed_checkpoint(cache_file: Path) -> tuple[bool, int, int]:
    """Validate a cached video JSON checkpoint so corrupt/partial files are re-run cleanly."""
    if not cache_file.is_file():
        return False, 0, 0
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and payload.get("completed") is True and isinstance(payload.get("records"), list):
            stats = payload.get("stats") or {}
            return True, int(stats.get("ocr_frames", len(payload["records"]))), len(payload["records"])
        if isinstance(payload, list):
            return True, len(payload), len(payload)
    except Exception:
        return False, 0, 0
    return False, 0, 0


def save_checkpoint_atomic(cache_file: Path, payload: dict[str, Any]) -> None:
    """Write checkpoint atomically via temporary file to avoid corruption on Ctrl+C."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_file.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_file)


def compile_final_parquet(cache_dir: Path, output_parquet: Path) -> int:
    """Compile all valid per-video JSON checkpoints into indexes/ocr_text.parquet."""
    import polars as pl

    print("\n" + "=" * 70)
    print(">>> Compiling OCR checkpoints into Parquet...")
    json_files = sorted(cache_dir.glob("*.json"))
    if not json_files:
        print("[WARN] No completed JSON checkpoints found.")
        return 0

    all_rows: list[dict[str, Any]] = []
    valid_videos = 0
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, dict):
                if payload.get("completed") is not True:
                    continue
                items = payload.get("records", [])
            elif isinstance(payload, list):
                items = payload
            else:
                continue
            valid_videos += 1
            for item in items:
                text = str(item.get("ocr_text", "")).strip()
                if not text:
                    continue
                all_rows.append({
                    "video_id": str(item["video_id"]),
                    "keyframe_name": str(item["keyframe_name"]),
                    "frame_id": int(item["frame_id"]),
                    "pts_time": float(item["pts_time"]),
                    "ocr_text": text,
                    "conf": float(item.get("conf", 1.0)),
                })
        except Exception:
            continue

    if valid_videos == 0:
        print("[WARN] No completed checkpoints found; leaving existing output untouched.")
        return 0

    schema = {
        "video_id": pl.Utf8,
        "keyframe_name": pl.Utf8,
        "frame_id": pl.Int64,
        "pts_time": pl.Float64,
        "ocr_text": pl.Utf8,
        "conf": pl.Float64,
    }
    df = pl.DataFrame(all_rows, schema=schema) if all_rows else pl.DataFrame(schema=schema)
    if len(df) > 0:
        df = df.sort(["video_id", "frame_id"])
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_parquet.with_suffix(".parquet.tmp")
    df.write_parquet(tmp_out)
    os.replace(tmp_out, output_parquet)
    print(f"Compiled {len(df):,} OCR records across {valid_videos}/{len(json_files)} videos -> {output_parquet}")
    return len(df)


class MediaFetcher:
    """Thread-safe image loader supporting local keyframe folders or HTTP Keep-Alive pools."""

    def __init__(self, media_base: str, max_workers: int = 12, timeout: float = 8.0, retries: int = 2):
        self.media_base = media_base.rstrip("/")
        self.is_http = self.media_base.startswith("http://") or self.media_base.startswith("https://")
        self.local_root = None if self.is_http else Path(media_base)
        self.timeout = timeout
        self.retries = retries
        self.max_workers = max(1, int(max_workers))
        self._tls = threading.local()

    def _session(self):
        import requests
        from requests.adapters import HTTPAdapter

        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=self.max_workers, pool_maxsize=self.max_workers)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            sess.headers.update({"User-Agent": "AIC-OCR-Extractor/2.0", "Connection": "keep-alive"})
            self._tls.session = sess
        return sess

    def fetch_one(self, video_id: str, keyframe_name: str) -> tuple[bytes | None, bool]:
        """Return (image_bytes, is_network_error). HTTP 404 is missing file, not network drop."""
        if not self.is_http:
            assert self.local_root is not None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                candidate = self.local_root / video_id / f"{keyframe_name}{ext}"
                if candidate.is_file():
                    return candidate.read_bytes(), False
            return None, False

        url = f"{self.media_base}/keyframes/{video_id}/{keyframe_name}.jpg"
        sess = self._session()
        last_net_err = False
        for attempt in range(self.retries + 1):
            try:
                resp = sess.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.content, False
                if resp.status_code == 404:
                    return None, False
                last_net_err = resp.status_code >= 500
            except Exception:
                last_net_err = True
            if attempt < self.retries:
                time.sleep(0.15 * (attempt + 1))
        return None, last_net_err

    def fetch_frames(self, video_id: str, frame_names: list[str]) -> dict[str, bytes]:
        if not frame_names:
            return {}
        results: dict[str, bytes] = {}
        net_errors = 0
        workers = min(self.max_workers, len(frame_names)) if self.is_http else min(4, len(frame_names))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, (data, is_net_err) in zip(frame_names, pool.map(lambda n: self.fetch_one(video_id, n), frame_names)):
                if data is not None:
                    results[name] = data
                elif is_net_err:
                    net_errors += 1
        # Fail fast if VPN/SSH dropped so incomplete video won't be marked finished.
        if net_errors >= 3 or (len(frame_names) > 0 and net_errors >= max(1, len(frame_names) // 2)):
            raise MediaConnectionError(
                f"Download failed for {video_id} ({net_errors}/{len(frame_names)} frames hit network errors)."
            )
        return results


def _prepare_onnx_cuda(use_gpu: bool) -> bool:
    if not use_gpu:
        return False
    try:
        import torch  # noqa: F401 - loads CUDA 12 / cuDNN DLLs from torch/lib on Windows
    except ImportError:
        pass
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    providers = ort.get_available_providers()
    has_cuda = "CUDAExecutionProvider" in providers
    if not has_cuda:
        print(f"[WARN] CUDAExecutionProvider unavailable ({providers}). Falling back to CPU; ensure onnxruntime-gpu is installed.")
    return has_cuda


def _torch_cuda_major() -> tuple[bool, int | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return False, None
        cuda_ver = str(getattr(torch.version, "cuda", "") or "")
        head = cuda_ver.split(".")[0]
        return True, (int(head) if head.isdigit() else None)
    except ImportError:
        return False, None


def _select_backend(
    backend: str,
    use_gpu: bool,
    rec_model_path: str | None = None,
    ort_version_fn: Callable[[], str] | None = None,
) -> tuple[str, bool]:
    """Select 'torch' or 'onnx' backend while avoiding CUDA 12/13 ONNX mismatches."""
    if not use_gpu:
        return ("onnx" if backend == "auto" else backend), False
    torch_cuda, torch_major = _torch_cuda_major()
    if backend == "torch":
        if not torch_cuda:
            print("[WARN] PyTorch CUDA unavailable; falling back to CPU.")
        return "torch", torch_cuda
    if backend == "onnx":
        return "onnx", _prepare_onnx_cuda(True)

    if rec_model_path is None:
        try:
            if ort_version_fn is None:
                import onnxruntime as ort
                ver_str = ort.__version__
            else:
                ver_str = ort_version_fn()
            ort_parts = tuple(int(p) for p in ver_str.split(".")[:2] if p.isdigit())
        except Exception:
            ort_parts = (0, 0)
        if torch_cuda and torch_major == 12 and ort_parts >= (1, 24):
            print("[INFO] PyTorch CUDA 12 + onnxruntime>=1.24 (CUDA 13) detected; switching to PyTorch GPU backend.")
            return "torch", True

    if _prepare_onnx_cuda(True):
        return "onnx", True
    if torch_cuda and rec_model_path is None:
        print("[INFO] Falling back to PyTorch GPU backend because ONNX CUDA is unavailable.")
        return "torch", True
    return "onnx", False


def _find_torch_module(obj: Any, max_depth: int = 4, _seen: set[int] | None = None):
    if obj is None or max_depth < 0:
        return None
    seen = _seen if _seen is not None else set()
    if id(obj) in seen:
        return None
    seen.add(id(obj))
    if hasattr(obj, "parameters") and callable(obj.parameters):
        return obj
    if isinstance(obj, (dict, list, tuple)):
        items = obj.values() if isinstance(obj, dict) else obj
        for item in items:
            found = _find_torch_module(item, max_depth - 1, seen)
            if found is not None:
                return found
    elif hasattr(obj, "__dict__"):
        for val in vars(obj).values():
            found = _find_torch_module(val, max_depth - 1, seen)
            if found is not None:
                return found
    return None


def _torch_obj_is_cuda(obj: Any) -> bool | None:
    mod = _find_torch_module(obj)
    if mod is None:
        return None
    try:
        param = next(mod.parameters())
        return bool(param.is_cuda)
    except StopIteration:
        return None


class RapidOCRExtractor:
    """Unified wrapper around RapidOCR detector + VieSVTR (vi/en) or RapidOCR recognizer."""

    def __init__(
        self,
        rec_engine: str = "viesvtr",
        backend: str = "auto",
        use_gpu: bool = True,
        det_box_thresh: float = 0.35,
        det_limit_len: int = 960,
        det_limit_type: str = "max",
        min_conf: float = 0.30,
        min_len: int = 2,
        rapidocr_lang: str = "latin",
        rec_model_path: str | None = None,
        rec_keys_path: str | None = None,
    ):
        from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

        self.rec_engine = rec_engine
        self.min_conf = float(min_conf)
        self.min_len = int(min_len)
        self.backend, self.use_cuda = _select_backend(backend, use_gpu, rec_model_path=rec_model_path)
        self.det_cuda = self.use_cuda
        self.rec_cuda = self.use_cuda

        engine_enum = EngineType.TORCH if self.backend == "torch" else EngineType.ONNXRUNTIME
        cuda_key = "EngineConfig.torch.use_cuda" if self.backend == "torch" else "EngineConfig.onnxruntime.use_cuda"

        versions_to_try = [OCRVersion.PPOCRV5, OCRVersion.PPOCRV4] if self.backend == "torch" else [OCRVersion.PPOCRV5]
        last_err: Exception | None = None
        self.detector = None
        for ocr_ver in versions_to_try:
            params: dict[str, Any] = {
                "Det.engine_type": engine_enum,
                "Det.ocr_version": ocr_ver,
                "Det.model_type": ModelType.MOBILE,
                "Det.lang_type": "ch",
                "Det.box_thresh": float(det_box_thresh),
                "Det.limit_side_len": int(det_limit_len),
                "Det.limit_type": str(det_limit_type),
                cuda_key: self.use_cuda,
            }
            if rec_engine == "rapidocr":
                params["Rec.engine_type"] = engine_enum
                params["Rec.ocr_version"] = ocr_ver
                params["Rec.model_type"] = ModelType.MOBILE
                params["Rec.lang_type"] = getattr(LangRec, rapidocr_lang.upper(), rapidocr_lang)
                if rec_model_path:
                    params["Rec.model_path"] = rec_model_path
                if rec_keys_path:
                    params["Rec.rec_keys_path"] = rec_keys_path

            try:
                detector = RapidOCR(params=params)
                detector(np.zeros((64, 64, 3), dtype=np.uint8), use_det=True, use_cls=False, use_rec=False)
                self.detector = detector
                break
            except ValueError as exc:
                last_err = exc
                if ocr_ver != versions_to_try[-1]:
                    print(f"[INFO] RapidOCR {self.backend} does not support {ocr_ver}; trying {versions_to_try[-1]}.")
                    continue
                raise

        if self.detector is None and last_err is not None:
            raise last_err

        self.viesvtr_rec = None
        if rec_engine == "viesvtr":
            self.viesvtr_rec = self._load_viesvtr(use_cuda=self.use_cuda, backend=self.backend)
            sess = getattr(self.viesvtr_rec, "sess", None)
            if sess is not None and hasattr(sess, "get_providers"):
                self.rec_cuda = "CUDAExecutionProvider" in sess.get_providers()
            else:
                cuda_flag = _torch_obj_is_cuda(self.viesvtr_rec)
                if cuda_flag is not None:
                    self.rec_cuda = cuda_flag

        text_det = getattr(self.detector, "text_det", None)
        det_sess = getattr(getattr(text_det, "session", None), "session", None)
        if det_sess is not None and hasattr(det_sess, "get_providers"):
            self.det_cuda = "CUDAExecutionProvider" in det_sess.get_providers()
        elif self.backend == "torch":
            cuda_flag = _torch_obj_is_cuda(text_det)
            if cuda_flag is not None:
                self.det_cuda = cuda_flag
        self.use_cuda = bool(self.det_cuda and self.rec_cuda)
        self.last_det_seconds = 0.0
        self.last_rec_seconds = 0.0

    @staticmethod
    def _load_viesvtr(use_cuda: bool, backend: str = "onnx"):
        from huggingface_hub import snapshot_download

        weight_file = "weights/viesvtr_v7.safetensors" if backend == "torch" else "weights/viesvtr_v7.onnx"
        repo_dir = Path(
            snapshot_download(
                "ngocthua830/viesvtr",
                allow_patterns=[weight_file, "viesvtr/*", "config.json"],
            )
        )
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        model_path = repo_dir / weight_file

        if backend == "torch":
            from viesvtr.infer import TorchRecognizer

            device = "cuda" if use_cuda else "cpu"
            sig = inspect.signature(TorchRecognizer.__init__)
            if "device" in sig.parameters:
                return TorchRecognizer(str(model_path), device=device)
            return TorchRecognizer(str(model_path))

        from viesvtr.infer import OnnxRecognizer

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        sig = inspect.signature(OnnxRecognizer.__init__)
        if "providers" in sig.parameters:
            return OnnxRecognizer(str(model_path), providers=providers)
        return OnnxRecognizer(str(model_path))

    def read_image_bytes(self, raw_bytes: bytes) -> list[dict[str, Any]]:
        import cv2

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return []

        if self.rec_engine == "rapidocr":
            t0 = time.perf_counter()
            out = self.detector(img_bgr, use_det=True, use_cls=True, use_rec=True)
            self.last_det_seconds = time.perf_counter() - t0
            self.last_rec_seconds = 0.0
            if out is None or not getattr(out, "txts", None):
                return []
            items: list[tuple[float, float, str, float]] = []
            boxes = getattr(out, "boxes", None)
            txts = out.txts
            scores = getattr(out, "scores", [1.0] * len(txts))
            for idx, (txt, prob) in enumerate(zip(txts, scores)):
                clean = " ".join(str(txt).split()).strip()
                score = float(prob)
                if len(clean) < self.min_len or score < self.min_conf:
                    continue
                if boxes is not None and idx < len(boxes):
                    box = np.asarray(boxes[idx])
                    y_pos, x_pos = float(box[:, 1].min()), float(box[:, 0].min())
                else:
                    y_pos, x_pos = float(idx), 0.0
                items.append((round(y_pos / 12.0), x_pos, clean, score))
            items.sort(key=lambda r: (r[0], r[1]))
            return [{"text": clean, "prob": round(score, 3)} for _, _, clean, score in items]

        # VieSVTR mode: PP-OCR box detection + Vietnamese/English CTC recognizer
        t_det = time.perf_counter()
        det_out = self.detector(img_bgr, use_det=True, use_cls=False, use_rec=False)
        self.last_det_seconds = time.perf_counter() - t_det
        boxes = getattr(det_out, "boxes", None)
        if boxes is None or len(boxes) == 0:
            self.last_rec_seconds = 0.0
            return []
        ordered_boxes = sorted(
            boxes,
            key=lambda b: (round(float(np.min(np.asarray(b)[:, 1])) / 12.0), float(np.min(np.asarray(b)[:, 0]))),
        )
        detected: list[dict[str, Any]] = []
        assert self.viesvtr_rec is not None
        t_rec = time.perf_counter()
        for box in ordered_boxes:
            crop_bgr = warp_text_box(img_bgr, box)
            if crop_bgr is None:
                continue
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            text, prob = self.viesvtr_rec(crop_rgb)
            clean = " ".join(str(text or "").split()).strip()
            score = float(0.0 if prob is None else prob)
            if len(clean) >= self.min_len and score >= self.min_conf:
                detected.append({"text": clean, "prob": round(score, 3)})
        self.last_rec_seconds = time.perf_counter() - t_rec
        return detected


def load_siglip_index(index_path: Path):
    import faiss

    try:
        return faiss.read_index(str(index_path), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
    except Exception:
        return faiss.read_index(str(index_path))


def reconstruct_video_vectors(siglip_index: Any, faiss_indices: list[int]) -> np.ndarray | None:
    if siglip_index is None or not faiss_indices:
        return None
    idx_arr = np.asarray(faiss_indices, dtype=np.int64)
    if hasattr(siglip_index, "reconstruct_batch"):
        return np.asarray(siglip_index.reconstruct_batch(idx_arr), dtype=np.float32)
    return np.asarray([siglip_index.reconstruct(int(i)) for i in idx_arr], dtype=np.float32)


def prepare_video_plan(
    frames: list[dict[str, Any]],
    siglip_index: Any,
    static_mode: str,
    static_threshold: float,
    max_static_run: int,
    stride: int = 1,
) -> tuple[list[dict[str, Any]], list[int], list[int]]:
    """Sort video frames, apply optional stride, and compute anchor ownership."""
    sorted_frames = sorted(frames, key=lambda x: (float(x["pts_time"]), int(x["frame_id"])))
    n = len(sorted_frames)
    if n == 0:
        return [], [], []
    step = max(1, int(stride))
    sampled = list(range(0, n, step))
    if static_mode == "siglip" and siglip_index is not None and "faiss_idx" in sorted_frames[0]:
        vectors = reconstruct_video_vectors(siglip_index, [int(sorted_frames[i]["faiss_idx"]) for i in sampled])
        max_steps = max(1, max_static_run // step) if max_static_run > 0 else 0
        sampled_owners = select_anchor_frames(vectors, threshold=static_threshold, max_static_run=max_steps)
        owner_of = [sampled[sampled_owners[i // step]] for i in range(n)]
    else:
        owner_of = [(i // step) * step for i in range(n)]
    anchors = sorted(set(owner_of))
    return sorted_frames, owner_of, anchors


def process_video_ocr(
    video_id: str,
    sorted_frames: list[dict[str, Any]],
    owner_of: list[int],
    anchors: list[int],
    raw_by_name: dict[str, bytes],
    extractor: RapidOCRExtractor,
    cache_file: Path,
    static_mode: str,
    max_static_run: int,
    stride: int = 1,
) -> tuple[int, int, int, int, float, float]:
    """Run OCR on anchor frames (plus optional pixel static filtering) and write atomic JSON."""
    import cv2

    anchor_results: dict[int, dict[str, Any]] = {}
    ocr_calls = 0
    det_seconds = 0.0
    rec_seconds = 0.0
    step = max(1, int(stride))

    if static_mode == "pixel":
        n = len(sorted_frames)
        effective_owner = [(i // step) * step for i in range(n)]
        anchor_idx = 0
        anchor_gray: np.ndarray | None = None
        for idx in range(0, n, step):
            frame = sorted_frames[idx]
            raw = raw_by_name.get(str(frame["keyframe_name"]))
            if raw is None:
                continue
            arr = np.frombuffer(raw, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            small_gray = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (64, 36))
            run_len = idx - anchor_idx
            within_run = max_static_run <= 0 or run_len <= max_static_run
            if anchor_gray is not None and within_run and is_pixel_static(small_gray, anchor_gray):
                for k in range(idx, min(idx + step, n)):
                    effective_owner[k] = anchor_idx
                continue
            anchor_idx = idx
            anchor_gray = small_gray
            for k in range(idx, min(idx + step, n)):
                effective_owner[k] = idx
            detected = extractor.read_image_bytes(raw)
            det_seconds += float(getattr(extractor, "last_det_seconds", 0.0))
            rec_seconds += float(getattr(extractor, "last_rec_seconds", 0.0))
            ocr_calls += 1
            if detected:
                anchor_results[idx] = {
                    "ocr_text": " | ".join(d["text"] for d in detected),
                    "conf": round(float(np.mean([d["prob"] for d in detected])), 3),
                    "details": detected,
                }
            else:
                anchor_results[idx] = {"ocr_text": "", "conf": 0.0}
        owner_of = effective_owner
    else:
        for idx in anchors:
            name = str(sorted_frames[idx]["keyframe_name"])
            raw = raw_by_name.get(name)
            if raw is None:
                continue
            detected = extractor.read_image_bytes(raw)
            det_seconds += float(getattr(extractor, "last_det_seconds", 0.0))
            rec_seconds += float(getattr(extractor, "last_rec_seconds", 0.0))
            ocr_calls += 1
            if detected:
                anchor_results[idx] = {
                    "ocr_text": " | ".join(d["text"] for d in detected),
                    "conf": round(float(np.mean([d["prob"] for d in detected])), 3),
                    "details": detected,
                }
            else:
                anchor_results[idx] = {"ocr_text": "", "conf": 0.0}

    records = propagate_video_records(video_id, sorted_frames, owner_of, anchor_results)
    inherited_count = sum(1 for r in records if "inherited_from" in r)
    payload = {
        "video_id": video_id,
        "completed": True,
        "engine": f"rapidocr+{extractor.rec_engine}",
        "static_mode": static_mode,
        "stride": step,
        "stats": {
            "total_frames": len(sorted_frames),
            "ocr_frames": ocr_calls,
            "skipped_static": len(sorted_frames) - ocr_calls,
            "records_with_text": len(records),
            "inherited_with_text": inherited_count,
        },
        "records": records,
    }
    save_checkpoint_atomic(cache_file, payload)
    return len(sorted_frames), ocr_calls, len(records), inherited_count, det_seconds, rec_seconds


def main():
    from src import config

    parser = argparse.ArgumentParser(description="Resumable RapidOCR (PP-OCRv5 + VieSVTR) Keyframe OCR Extractor.")
    parser.add_argument("--media-base", default="http://localhost:8007", help="Media server URL or local keyframes directory")
    parser.add_argument("--rec-engine", choices=("viesvtr", "rapidocr"), default="viesvtr", help="Recognition weights: Vietnamese+English VieSVTR (default) or PP-OCRv5 rapidocr")
    parser.add_argument("--backend", choices=("auto", "torch", "onnx"), default="auto", help="Execution backend (auto picks PyTorch CUDA when ORT mismatches CUDA 12)")
    parser.add_argument("--rapidocr-lang", default="latin", help="Language pack when --rec-engine=rapidocr")
    parser.add_argument("--rec-model-path", default=None, help="Optional custom recognition .onnx path when --rec-engine=rapidocr")
    parser.add_argument("--rec-keys-path", default=None, help="Optional custom dictionary .txt path when --rec-engine=rapidocr")
    parser.add_argument("--static-mode", choices=("siglip", "pixel", "none"), default="siglip", help="Static frame deduplication mode")
    parser.add_argument("--static-threshold", type=float, default=0.992, help="SigLIP cosine threshold to treat a frame as static against its anchor")
    parser.add_argument("--max-static-run", type=int, default=12, help="Force a fresh anchor OCR after N static frames (0 = unlimited)")
    parser.add_argument("--stride", type=int, default=1, help="Sample every Nth frame and inherit OCR to skipped intermediate frames (default: 1)")
    parser.add_argument("--det-box-thresh", type=float, default=0.35, help="PP-OCRv5 detection box threshold")
    parser.add_argument("--det-limit-len", type=int, default=960, help="PP-OCRv5 detection side size limit")
    parser.add_argument("--det-limit-type", choices=("max", "min"), default="max", help="Resize longest (max, faster) or shortest (min) side to --det-limit-len")
    parser.add_argument("--min-conf", type=float, default=0.30, help="Minimum recognized text confidence")
    parser.add_argument("--min-len", type=int, default=2, help="Minimum recognized text length")
    parser.add_argument("--workers", type=int, default=12, help="Parallel image download workers per video")
    parser.add_argument("--prefixes", default="ALL", help="Video prefixes to process, e.g. L01,L02 or ALL")
    parser.add_argument("--limit-videos", type=int, default=0, help="Process at most N uncached videos (0 = unlimited)")
    parser.add_argument("--max-hours", type=float, default=0.0, help="Stop gracefully after N hours (0 = unlimited)")
    parser.add_argument("--cache-dir", type=Path, default=config.DATA_DIR / "ocr_cache_v2", help="Per-video checkpoint JSON directory")
    parser.add_argument("--output", type=Path, default=config.INDEX_DIR / "ocr_text.parquet", help="Compiled output Parquet path")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution instead of CUDA")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing video checkpoints")
    parser.add_argument("--compile-only", action="store_true", help="Compile existing checkpoints into Parquet and exit")
    parser.add_argument("--no-compile-on-exit", action="store_true", help="Skip Parquet compilation when stopping early or finishing")
    args = parser.parse_args()

    if args.compile_only:
        compile_final_parquet(args.cache_dir, args.output)
        return

    import polars as pl

    fetcher = MediaFetcher(args.media_base, max_workers=args.workers)
    if fetcher.is_http:
        print(f"Checking media server at {args.media_base} ...")
        data, net_err = fetcher.fetch_one("L01_V001", "001")
        if data is None and net_err:
            print(f"[ERROR] Cannot reach media server at {args.media_base}")
            print("  Ensure OpenVPN + SSH tunnel are running:")
            print("  ssh -N -o ExitOnForwardFailure=yes -L 8007:localhost:8008 team12@192.168.28.112")
            sys.exit(1)
        print("Media server reachable!\n")
    elif not Path(args.media_base).is_dir():
        print(f"[ERROR] Local keyframes directory not found: {args.media_base}")
        sys.exit(1)

    print(f"Loading metadata from {config.METADATA_PATH} ...")
    meta_df = pl.read_parquet(config.METADATA_PATH)
    all_videos = sorted(meta_df["video_id"].unique().to_list())
    if args.prefixes != "ALL":
        prefixes = [p.strip().upper() for p in args.prefixes.split(",") if p.strip()]
        all_videos = [v for v in all_videos if any(v.startswith(p) for p in prefixes)]

    siglip_index = None
    if args.static_mode == "siglip":
        siglip_index_path = config.INDEX_DIR / "faiss_siglip.index"
        if not siglip_index_path.is_file():
            siglip_index_path = getattr(config, "FAISS_INDEX_PATH", siglip_index_path)
        if siglip_index_path.is_file():
            print(f"Loading local SigLIP index for zero-network static dedup: {siglip_index_path} ...")
            siglip_index = load_siglip_index(siglip_index_path)
        else:
            print(f"[WARN] SigLIP index not found at {siglip_index_path}; disabling SigLIP static dedup.")
            args.static_mode = "none"

    pending: list[str] = []
    done_before = 0
    for vid in all_videos:
        if not args.overwrite and load_completed_checkpoint(args.cache_dir / f"{vid}.json")[0]:
            done_before += 1
        else:
            pending.append(vid)

    if args.limit_videos > 0:
        pending = pending[: args.limit_videos]

    print(
        f"Videos total={len(all_videos)} | already cached={done_before} | pending={len(pending)} | "
        f"rec_engine={args.rec_engine} | static={args.static_mode} (thresh={args.static_threshold}, max_run={args.max_static_run})"
    )
    if not pending:
        if not args.no_compile_on_exit:
            compile_final_parquet(args.cache_dir, args.output)
        return

    print("Initializing OCR models ...")
    extractor = RapidOCRExtractor(
        rec_engine=args.rec_engine,
        backend=args.backend,
        use_gpu=not args.cpu,
        det_box_thresh=args.det_box_thresh,
        det_limit_len=args.det_limit_len,
        det_limit_type=args.det_limit_type,
        min_conf=args.min_conf,
        min_len=args.min_len,
        rapidocr_lang=args.rapidocr_lang,
        rec_model_path=args.rec_model_path,
        rec_keys_path=args.rec_keys_path,
    )
    print(
        f"OCR models ready (backend={extractor.backend}, CUDA={extractor.use_cuda}, "
        f"det_cuda={extractor.det_cuda}, rec_cuda={extractor.rec_cuda})\n"
    )

    cols = ["keyframe_name", "frame_id", "pts_time"] + (["faiss_idx"] if "faiss_idx" in meta_df.columns else [])
    grouped = {vid: rows_df.to_dicts() for vid, rows_df in meta_df.select(["video_id", *cols]).partition_by("video_id", as_dict=True).items()}
    # Polars partition_by(..., as_dict=True) returns tuple keys `(vid,)` in modern versions.
    vid_frames = {(k[0] if isinstance(k, tuple) else k): v for k, v in grouped.items()}

    plans = {}
    for vid in pending:
        sorted_frames, owner_of, anchors = prepare_video_plan(
            vid_frames.get(vid, []),
            siglip_index=siglip_index,
            static_mode=args.static_mode,
            static_threshold=args.static_threshold,
            max_static_run=args.max_static_run,
            stride=args.stride,
        )
        plans[vid] = (sorted_frames, owner_of, anchors)

    def fetch_video_anchors(vid: str) -> dict[str, bytes]:
        sorted_frames, _, anchors = plans[vid]
        names = [str(sorted_frames[i]["keyframe_name"]) for i in anchors]
        return fetcher.fetch_frames(vid, names)

    start_time = time.time()
    deadline = start_time + args.max_hours * 3600.0 if args.max_hours > 0 else None
    processed_now = 0
    total_frames_now = 0
    total_ocr_calls = 0

    try:
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            future_map: dict[int, Future] = {}
            if pending:
                future_map[0] = prefetch_pool.submit(fetch_video_anchors, pending[0])

            for idx, vid in enumerate(pending):
                if deadline is not None and time.time() >= deadline:
                    print(f"\n[STOP] Reached --max-hours={args.max_hours}. Stopping gracefully for later resume.")
                    break
                if idx + 1 < len(pending) and (deadline is None or time.time() < deadline):
                    future_map[idx + 1] = prefetch_pool.submit(fetch_video_anchors, pending[idx + 1])

                t0 = time.time()
                raw_by_name = future_map.pop(idx).result()
                dl_wait = time.time() - t0
                sorted_frames, owner_of, anchors = plans[vid]
                n_total, n_ocr, n_txt, n_inh, det_s, rec_s = process_video_ocr(
                    video_id=vid,
                    sorted_frames=sorted_frames,
                    owner_of=owner_of,
                    anchors=anchors,
                    raw_by_name=raw_by_name,
                    extractor=extractor,
                    cache_file=args.cache_dir / f"{vid}.json",
                    static_mode=args.static_mode,
                    max_static_run=args.max_static_run,
                    stride=args.stride,
                )
                elapsed = time.time() - t0
                processed_now += 1
                total_frames_now += n_total
                total_ocr_calls += n_ocr

                avg_per_vid = (time.time() - start_time) / processed_now
                eta_batch_h = (len(pending) - processed_now) * avg_per_vid / 3600.0
                eta_all_h = (len(all_videos) - done_before - processed_now) * avg_per_vid / 3600.0
                skip_pct = (100.0 * (n_total - n_ocr) / n_total) if n_total else 0.0
                print(
                    f"[{done_before + processed_now:03d}/{len(all_videos):03d}] {vid:<10}: "
                    f"{n_total:4d} frames ({n_ocr:4d} OCR / {skip_pct:4.1f}% skip) | "
                    f"{n_txt:3d} txt (+{n_inh:3d}) | {elapsed:5.1f}s (dl={dl_wait:4.1f}s det={det_s:4.1f}s rec={rec_s:4.1f}s) | "
                    f"ETA_batch {eta_batch_h:.2f}h | ETA_all {eta_all_h:.1f}h"
                )
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Ctrl+C received. Completed videos are safely checkpointed.")
    except MediaConnectionError as exc:
        print(f"\n[NETWORK PAUSED] {exc}")
        print("Re-run the same command after OpenVPN/SSH recovers to resume seamlessly.")
    finally:
        if not args.no_compile_on_exit:
            compile_final_parquet(args.cache_dir, args.output)
        total_h = (time.time() - start_time) / 3600.0
        print(
            f"Session summary: processed={processed_now} videos | frames={total_frames_now:,} | "
            f"GPU OCR calls={total_ocr_calls:,} | elapsed={total_h:.2f}h"
        )


if __name__ == "__main__":
    main()

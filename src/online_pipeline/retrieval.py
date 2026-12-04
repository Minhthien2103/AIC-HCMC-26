import sys
import faiss
import numpy as np
import polars as pl
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))


class RetrievalEngine:
    def __init__(self, index_path: Path, metadata_path: Path):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = None
        self.meta_df = None
        self._video_row_index: dict[str, np.ndarray] | None = None
        self.load_error = ""

        self._load_engine()

    def _load_engine(self):
        print("Loading FAISS index and Metadata")

        try:
            if self.index_path.exists() and self.metadata_path.exists():
                self.index = faiss.read_index(str(self.index_path))
                self.meta_df = pl.read_parquet(self.metadata_path)
                if self.index.ntotal != self.meta_df.height:
                    raise ValueError(
                        f"FAISS ntotal ({self.index.ntotal}) != metadata rows ({self.meta_df.height})"
                    )
                if "faiss_idx" not in self.meta_df.columns:
                    raise ValueError("metadata.parquet is missing faiss_idx")
                expected = list(range(self.meta_df.height))
                actual = self.meta_df["faiss_idx"].cast(pl.Int64).to_list()
                if actual != expected:
                    raise ValueError("metadata faiss_idx must be contiguous 0..N-1")
            else:
                missing = [str(p) for p in (self.index_path, self.metadata_path) if not p.exists()]
                self.load_error = f"Path not found: {', '.join(missing)}"
                print(f"    {self.load_error}")

        except Exception as e:
            self.load_error = f"{self.index_path} / {self.metadata_path}: {e}"
            print(f"    Loading FAISS, Metadata Error: {e}")
            self.index = None
            self.meta_df = None

    def require_loaded(self) -> None:
        # The server still starts without an index, but a search must not look like "no results".
        if self.index is None or self.meta_df is None:
            raise RuntimeError(f"FAISS index/metadata not loaded. {self.load_error}")


    def search(self, query_vector: np.ndarray, top_k: int = 100) -> list[dict]:
        results = self.search_batch(query_vector, top_k=top_k)
        return results[0] if results else []

    def search_batch(self, query_vectors: np.ndarray, top_k: int = 100) -> list[list[dict]]:
        """Search multiple text vectors in one FAISS call.

        FAISS remains CPU-backed in Colab, while batching removes Python-call
        overhead after CLIP encodes all query variants on CUDA.
        """
        self.require_loaded()

        query_vectors = np.asarray(query_vectors, dtype="float32")
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)
        if query_vectors.ndim != 2:
            raise ValueError(f"Query vectors must be 2D, got shape {query_vectors.shape}")
        if query_vectors.shape[1] != self.index.d:
            raise ValueError(f"Query dimension {query_vectors.shape[1]} != index dimension {self.index.d}")
        top_k = max(0, min(int(top_k), int(self.index.ntotal)))
        if top_k == 0 or query_vectors.shape[0] == 0:
            return []
        scores, faiss_indices = self.index.search(query_vectors, top_k)
        results: list[list[dict]] = []
        for row_scores, row_indices in zip(scores, faiss_indices):
            ranked: list[dict] = []
            for score, index in zip(row_scores, row_indices):
                f_idx = int(index)
                if f_idx == -1:
                    continue
                row = self.meta_df.row(f_idx, named=True)
                row["score"] = float(score)
                ranked.append(row)
            results.append(ranked)
        return results


    def dense_view(self):
        """(vectors, video_codes, times) for scoring every frame, or None when unsupported.

        The vectors are a zero-copy view of a flat index. Rows must keep each video's
        keyframes adjacent and in time order, as metadata_loader writes them.
        """
        if getattr(self, "_dense", None) is None:
            self._dense = False
            try:
                self.require_loaded()
                vectors = faiss.rev_swig_ptr(self.index.get_xb(), self.index.ntotal * self.index.d)
                vectors = vectors.reshape(self.index.ntotal, self.index.d)
                codes = self.meta_df["video_id"].cast(pl.Categorical).to_physical().to_numpy()
                times = self.meta_df["pts_time"].cast(pl.Float32).to_numpy()
                same = codes[1:] == codes[:-1]
                ordered = bool((times[1:][same] >= times[:-1][same]).all())
                contiguous = int((~same).sum()) + 1 == self.meta_df["video_id"].n_unique()
                if ordered and contiguous:
                    self._dense = (vectors, codes, times)
                else:
                    print("    Segment scoring disabled: metadata rows are not grouped by video and time")
            except Exception as e:
                print(f"    Segment scoring disabled: {e}")
        return self._dense or None

    def dense_scores(self, query_vectors: np.ndarray) -> np.ndarray:
        """Inner product of every query vector with every frame: shape (queries, frames)."""
        vectors = self.dense_view()[0]
        queries = np.asarray(query_vectors, dtype="float32").reshape(-1, self.index.d)
        return np.ascontiguousarray((vectors @ queries.T).T)


    def search_in_video(self, query_vector: np.ndarray, video_id: str, top_k: int = 5) -> list[dict]:
        ranked = self.search_in_video_batch(query_vector, video_id=video_id, top_k=top_k)
        return ranked[0] if ranked else []


    def _video_faiss_indices(self, video_id: str) -> np.ndarray | None:
        if self.meta_df is None:
            return None
        row_index = getattr(self, "_video_row_index", None)
        if row_index is None:
            grouped: dict[str, list[int]] = {}
            for faiss_idx, vid in enumerate(self.meta_df["video_id"].to_list()):
                grouped.setdefault(vid, []).append(faiss_idx)
            row_index = {
                vid: np.asarray(indices, dtype=np.int64) for vid, indices in grouped.items()
            }
            self._video_row_index = row_index
        return row_index.get(video_id)

    def search_in_video_batch(self, query_vectors: np.ndarray, video_id: str, top_k: int = 5) -> list[list[dict]]:
        """Search one video's vectors once for many query variants."""
        self.require_loaded()

        faiss_indices = self._video_faiss_indices(video_id)
        if faiss_indices is None or len(faiss_indices) == 0:
            print(f"Video {video_id} doesn't has metadata")
            return []

        if hasattr(self.index, "reconstruct_batch"):
            vid_vectors = np.asarray(self.index.reconstruct_batch(faiss_indices), dtype="float32")
        else:
            vid_vectors = np.array([self.index.reconstruct(int(i)) for i in faiss_indices], dtype="float32")

        vectors = np.asarray(query_vectors, dtype="float32")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[1] != self.index.d:
            shape = vectors.shape[1] if vectors.ndim == 2 else vectors.shape
            raise ValueError(f"Query dimension {shape} != index dimension {self.index.d}")
        top_k = max(0, min(int(top_k), len(faiss_indices)))
        if top_k == 0:
            return [[] for _ in range(vectors.shape[0])]
        scores = np.dot(vectors, vid_vectors.T)
        output: list[list[dict]] = []
        for row_scores in scores:
            top_indices = np.argsort(row_scores)[::-1][:top_k]
            selected_rows = self.meta_df[faiss_indices[top_indices].tolist()].to_dicts()
            for row, index in zip(selected_rows, top_indices):
                row["score"] = float(row_scores[index])
            output.append(selected_rows)
        return output

import numpy as np
import polars as pl
import pytest

from src.online_pipeline.retrieval import RetrievalEngine


@pytest.mark.parametrize('index_bytes', [None, b'not a faiss index'], ids=['missing', 'corrupt'])
def test_search_reports_why_the_index_did_not_load(tmp_path, index_bytes):
    index_path = tmp_path / 'broken.index'
    metadata_path = tmp_path / 'metadata.parquet'
    pl.DataFrame({'faiss_idx': [0], 'video_id': ['V']}).write_parquet(metadata_path)
    if index_bytes is not None:
        index_path.write_bytes(index_bytes)

    engine = RetrievalEngine(index_path, metadata_path)  # the server still starts

    query = np.zeros((1, 4), dtype=np.float32)
    with pytest.raises(RuntimeError, match='broken.index'):
        engine.search(query)
    with pytest.raises(RuntimeError, match='broken.index'):
        engine.search_in_video(query, 'V')

import unicodedata

import polars as pl

from src.online_pipeline.text_search import TextSearchEngine


def test_search_merges_nearby_frames_and_ranks_richer_matches_first(tmp_path):
    rows = [
        ('ONE', 0.0, 'cầu'),
        # Samples 4 s apart chain into one cluster; a 5 s gap starts a new one.
        ('MANY', 8.0, 'cầu'), ('MANY', 0.0, 'cầu'), ('MANY', 4.0, 'cầu'), ('MANY', 13.0, 'cầu'),
        ('BOTH', 0.0, 'cầu'), ('BOTH', 4.0, 'cầu 115'), ('BOTH', 40.0, '115'),
        ('NONE', 0.0, 'cầuu'),
    ]
    path = tmp_path / 'ocr.parquet'
    pl.DataFrame({
        'video_id': [v for v, _, _ in rows],
        'keyframe_name': [str(int(t)) for _, t, _ in rows],
        'frame_id': [int(t * 25) for _, t, _ in rows],
        'pts_time': [t for _, t, _ in rows],
        'ocr_text': [text for _, _, text in rows],
    }).write_parquet(path)
    engine = TextSearchEngine(path)

    hits, warning = engine.search(['cầu', '115'])

    assert not warning
    assert [(h['video_id'], h['keyframe_name']) for h in hits] == [
        ('BOTH', '4'), ('BOTH', '40'), ('MANY', '0'), ('MANY', '13'), ('ONE', '0')]
    assert hits[0]['keyword'] == 'cầu, 115'
    assert engine.search([]) == ([], '')


def test_search_without_ocr_table_returns_warning(tmp_path):
    hits, warning = TextSearchEngine(tmp_path / 'missing.parquet').search(['cầu'])
    assert hits == []
    assert warning


def test_unaccented_keyword_ignores_diacritics_but_accented_keyword_does_not(tmp_path):
    texts = ['ĐƯỜNG SÀI GÒN', 'duong sai gon', 'Đường Sài Gón', 'SAI GONG']
    path = tmp_path / 'ocr.parquet'
    pl.DataFrame({
        'video_id': ['V'] * len(texts),
        'keyframe_name': [str(i) for i in range(len(texts))],
        'frame_id': list(range(len(texts))),
        'pts_time': [float(i) for i in range(len(texts))],
        'ocr_text': texts,
    }).write_parquet(path)
    engine = TextSearchEngine(path)

    def names(keyword):
        return sorted(name for _, name in engine.search_candidates([keyword]))

    assert names('sai gon') == ['0', '1', '2']
    assert names('Duong') == ['0', '1', '2']
    assert names('sài gòn') == ['0']
    assert names(unicodedata.normalize('NFD', 'sài gòn')) == ['0']
    assert names('đường') == ['0', '2']
    assert engine.search_candidates(['sai gon'])[('V', '0')]['matched_text'] == 'ĐƯỜNG SÀI GÒN'


def test_ocr_keyword_matches_whole_words_only(tmp_path):
    texts = ['06830807', 'HTV9 | 08', '(08)', 'số 08, quận 1', 'SÀI GÒN', 'SÀI GÒNG', '08h']
    path = tmp_path / 'ocr.parquet'
    pl.DataFrame({
        'video_id': ['V'] * len(texts),
        'keyframe_name': [str(i) for i in range(len(texts))],
        'frame_id': list(range(len(texts))),
        'pts_time': [float(i) for i in range(len(texts))],
        'ocr_text': texts,
    }).write_parquet(path)
    engine = TextSearchEngine(path)

    assert sorted(name for _, name in engine.search_candidates(['08'])) == ['1', '2', '3']
    assert sorted(name for _, name in engine.search_candidates(['sài gòn'])) == ['4']

"""Exercise real service methods without importing the GPU-loading ASGI app.

Run with: python -m unittest discover -s tests -p test_manual_ocr_service.py
"""
import ast
import logging
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import polars as pl
from src.online_pipeline.score_fusion import (
    normalized_score, unit_score, weighted_rrf, temporal_neighborhood_boost,
)
from src.online_pipeline.segment_search import event_scores, segment_totals, top_indices


tree = ast.parse((Path(__file__).resolve().parents[1] / 'src/server.py').read_text(encoding='utf-8'))
service_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SearchService')
namespace = {'config': SimpleNamespace(ENABLE_OCR_SEARCH=True, AUTO_OCR_EXTRACTION=False, OCR_BOOST_WEIGHT=0.35,
                                       OCR_MATCH_WINDOW=2.0, MIXED_IMAGE_WEIGHT=0.8, MIXED_TEXT_WEIGHT=0.2,
                                       RRF_RANK_CONSTANT=60, SEGMENT_WINDOW_FORWARD=30.0,
                                       SEGMENT_WINDOW_BACK=5.0, SEGMENT_LATER_WEIGHT=1.0),
             'np': np, 'pl': pl, 'logger': logging.getLogger(__name__), 'normalized_score': normalized_score,
             'unit_score': unit_score, 'weighted_rrf': weighted_rrf,
             'temporal_neighborhood_boost': temporal_neighborhood_boost,
             'event_scores': event_scores, 'segment_totals': segment_totals, 'top_indices': top_indices}
exec(compile('from __future__ import annotations\n' + ast.unparse(service_node), 'SearchService', 'exec'), namespace)


class OCR:
    def __init__(self):
        self.keywords = None
        self.extracted = False

    def extract_deterministic_keywords(self, query):
        self.extracted = True
        return ['115'] if '115' in query else []

    def search_candidates(self, keywords, boost_score):
        self.keywords = keywords
        return {('V', '002'): {'boost': boost_score, 'matched_keyword': keywords[0]},
                ('outside', '999'): {'boost': boost_score, 'matched_keyword': keywords[0]}}


class ManualOCRTests(unittest.TestCase):
    def setUp(self):
        self.service = namespace['SearchService'].__new__(namespace['SearchService'])
        self.service.text_search = OCR()
        self.service.encode_and_expand_query = lambda q: (q, [])
        self.service.retrieve_text = lambda *a, **kw: self.rows()
        frames = pl.DataFrame([dict(row, pts_time=float(i)) for i, row in enumerate(self.rows())]).drop('score', 'score_space')
        self.service.retriever = SimpleNamespace(
            search=lambda *a, **kw: self.rows(), meta_df=frames,
            dense_view=lambda: (None, np.zeros(2, dtype=np.int64), np.array([0.0, 1.0], dtype=np.float32)),
            dense_scores=lambda vectors: np.tile(np.array([0.6, 0.4], dtype=np.float32), (len(vectors), 1)))
        self.service.encode_query_variants = lambda q: (np.zeros((1, 3), dtype=np.float32), [q])
        self.service.query_preparations = {q: {'weights': [1.0]} for q in 'abc'}
        self.service.format_results = lambda rows, limit: rows[:limit]

    def rows(self):
        return [dict(video_id='V', keyframe_name='001', frame_id=10, score=0.6, score_space='unit'),
                dict(video_id='V', keyframe_name='002', frame_id=20, score=0.4, score_space='unit')]

    def test_manual_phrase_overrides_regex_without_adding_candidates(self):
        rows = self.service.apply_ocr_boost(self.rows(), '115', '  HTV7  ')
        self.assertEqual(self.service.text_search.keywords, ['htv7'])
        self.assertFalse(self.service.text_search.extracted)
        self.assertEqual([r['keyframe_name'] for r in rows], ['002', '001'])
        self.assertAlmostEqual(rows[0]['score'], 0.75 / 1.35)
        self.assertAlmostEqual(rows[1]['score'], 0.6 / 1.35)

    def test_blank_skips_auto_regex_by_default_and_can_opt_in(self):
        self.assertEqual(self.service.apply_ocr_boost(self.rows(), '115', '  '), self.rows())
        self.assertFalse(self.service.text_search.extracted)
        self.assertIsNone(self.service.text_search.keywords)
        self.assertEqual(self.service.apply_ocr_boost(self.rows(), 'woman cycling'), self.rows())
        namespace['config'].AUTO_OCR_EXTRACTION = True
        try:
            rows = self.service.apply_ocr_boost(self.rows(), '115', '  ')
            self.assertTrue(self.service.text_search.extracted)
            self.assertEqual(self.service.text_search.keywords, ['115'])
            self.assertEqual([r['keyframe_name'] for r in rows], ['002', '001'])
        finally:
            namespace['config'].AUTO_OCR_EXTRACTION = False

    def test_missing_ocr_store_keeps_visual_results(self):
        self.service.text_search = None
        self.assertEqual(self.service.apply_ocr_boost(self.rows(), '115', 'HTV7'), self.rows())

    def test_comma_alternatives_trim_deduplicate_and_preserve_phrases(self):
        rows = self.service.apply_ocr_boost(self.rows(), 'visual query',
                                            ' 115, Ambulance, ,115, AMBULANCE, emergency vehicle, ')
        self.assertEqual(self.service.text_search.keywords, ['115', 'ambulance', 'emergency vehicle'])
        self.assertFalse(self.service.text_search.extracted)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]['score'], 0.75 / 1.35)

    def test_only_commas_does_not_boost_or_fall_back_to_regex(self):
        self.assertEqual(self.service.apply_ocr_boost(self.rows(), '115', ' , , '), self.rows())
        self.assertIsNone(self.service.text_search.keywords)
        self.assertFalse(self.service.text_search.extracted)

    def test_manual_ocr_applies_once_for_one_two_and_three_events(self):
        for queries in (['a'], ['a', 'b'], ['a', 'b', 'c']):
            with self.subTest(queries=queries):
                baseline = self.service.process_multi_event_query(queries)
                result = self.service.process_multi_event_query(queries, ocr_text='HTV7')
                scores = {r['keyframe_name']: r['score'] for r in baseline}
                self.assertEqual(len(result), len(baseline))
                for row in result:
                    self.assertAlmostEqual(row['score'],
                                           (scores[row['keyframe_name']] + (0.35 if row['keyframe_name'] == '002' else 0)) / 1.35)
                self.assertEqual(result, self.service.process_multi_event_query(queries, ocr_text='HTV7'))


class OCRTimeWindowTests(unittest.TestCase):
    def test_boost_covers_nearby_frames_of_the_same_video_only(self):
        service = namespace['SearchService'].__new__(namespace['SearchService'])
        service.text_search = SimpleNamespace(search_candidates=lambda *a, **kw: {
            ('V', '005'): {'matched_keyword': 'htv', 'pts_time': 4.0}})
        rows = [dict(video_id=video, keyframe_name=name, pts_time=time, score=0.5, score_space='unit')
                for video, name, time in (('V', '003', 2.0), ('V', '007', 6.0), ('V', '008', 6.5),
                                          ('V', '002', 1.0), ('W', '005', 4.0))]
        result = service.apply_ocr_boost(rows, '', 'htv')
        self.assertEqual({(r['video_id'], r['keyframe_name']) for r in result if r.get('ocr_match')},
                         {('V', '003'), ('V', '007')})


class MixedSearchTests(unittest.TestCase):
    def setUp(self):
        self.service = namespace['SearchService'].__new__(namespace['SearchService'])
        self.service.format_results = lambda rows, limit: rows[:limit]

    def test_configured_weights_apply_to_their_own_modality(self):
        queries = []
        self.service.encode_and_expand_query = lambda text: (np.array([[1.0, 0.0]]), [text])
        self.service.decode_base64_image = lambda data: data
        self.service.encoder = SimpleNamespace(encode_image=lambda image: np.array([0.0, 1.0]))
        self.service.retriever = SimpleNamespace(search=lambda vector, top_k: queries.append(vector) or [])
        self.service.mixed_search('image', 'text')
        text_part, image_part = queries[0][0]
        self.assertAlmostEqual(float(image_part / text_part), 0.8 / 0.2, places=5)

    def test_weak_visual_match_cannot_jump_to_top_on_ocr_alone(self):
        # Raw SigLIP cosines sit in a narrow band; the last of 100 candidates matches OCR.
        self.service.retriever = SimpleNamespace(search=lambda *a, **kw: [
            dict(faiss_idx=i, video_id='V', keyframe_name=f'{i:03d}', score=0.15 - i * 0.001)
            for i in range(100)])
        self.service.text_search = SimpleNamespace(search_candidates=lambda *a, **kw: {
            ('V', '099'): {'matched_keyword': 'htv'}})
        self.service.decode_base64_image = lambda data: data
        self.service.encoder = SimpleNamespace(encode_image=lambda image: np.array([0.0, 1.0]))
        result = self.service.mixed_search('image', None, ocr_text='htv')
        self.assertEqual(result[0]['keyframe_name'], '000')
        self.assertLess([r['keyframe_name'] for r in result].index('099'), 99)


class ASROnlySearchTests(unittest.TestCase):
    def setUp(self):
        self.service = namespace['SearchService'].__new__(namespace['SearchService'])
        self.service.format_results = lambda rows, limit: rows[:limit]
        frames = [('A', '001', 5.0), ('A', '003', 22.0), ('A', '002', 20.0), ('B', '001', 21.0), ('B', '002', 60.0)]
        meta = pl.DataFrame([dict(faiss_idx=i, video_id=v, keyframe_name=n, pts_time=t, frame_id=int(t * 25))
                             for i, (v, n, t) in enumerate(frames)])
        self.service.retriever = SimpleNamespace(meta_df=meta, require_loaded=lambda: None)

    def search(self, hits, **kwargs):
        self.service.asr_search = SimpleNamespace(search=lambda text: (hits, ''))
        return self.service.asr_only_search('x', **kwargs)

    @staticmethod
    def hit(video, start):
        return dict(video_id=video, start=start, end=start + 15, keyword='x', text='X', matched=1)

    def test_one_first_frame_per_segment_in_ranked_order(self):
        # B comes first in ranking although it starts later; the segment at 40s has no keyframe.
        rows, message = self.search([self.hit('B', 13.0), self.hit('A', 13.0), self.hit('A', 40.0)])
        self.assertFalse(message)
        self.assertEqual([(r['video_id'], r['keyframe_name']) for r in rows], [('B', '001'), ('A', '002')])
        self.assertGreater(rows[0]['score'], rows[1]['score'])
        self.assertEqual(rows[0]['asr_match'], dict(keyword='x', text='X', start=13.0, end=28.0))
        self.assertEqual(len(self.search([self.hit('B', 13.0), self.hit('A', 13.0)], top_k=1)[0]), 1)

    def test_manual_ocr_still_applies(self):
        self.service.text_search = SimpleNamespace(search_candidates=lambda *a, **kw: {
            ('A', '002'): {'matched_keyword': 'htv'}})
        rows, _ = self.search([self.hit('B', 13.0), self.hit('A', 13.0)], ocr_text='htv')
        self.assertEqual(rows[0]['video_id'], 'A')

    def test_no_match_explains_empty_result(self):
        rows, message = self.search([])
        self.assertEqual(rows, [])
        self.assertTrue(message)


class OCROnlySearchTests(unittest.TestCase):
    def setUp(self):
        self.service = namespace['SearchService'].__new__(namespace['SearchService'])
        self.service.format_results = lambda rows, limit: rows[:limit]
        meta = pl.DataFrame([dict(faiss_idx=i, video_id=v, keyframe_name=n, pts_time=float(i), frame_id=i * 25)
                             for i, (v, n) in enumerate([('A', '001'), ('A', '002'), ('B', '001')])])
        self.service.retriever = SimpleNamespace(meta_df=meta, require_loaded=lambda: None)

    def search(self, hits, text='Cầu, 115, cầu', **kwargs):
        def engine_search(keywords):
            self.keywords = keywords
            return hits, ''
        self.service.text_search = SimpleNamespace(search=engine_search)
        return self.service.ocr_only_search(text, **kwargs)

    def test_frames_keep_ranked_order_and_show_their_keywords(self):
        hits = [dict(video_id=v, keyframe_name=n, keyword=k, matched=1)
                for v, n, k in (('B', '001', 'cầu'), ('A', '002', '115'))]
        rows, message = self.search(hits)
        self.assertFalse(message)
        self.assertEqual(self.keywords, ['cầu', '115'])
        self.assertEqual([(r['video_id'], r['keyframe_name'], r['ocr_match']) for r in rows],
                         [('B', '001', 'cầu'), ('A', '002', '115')])
        self.assertEqual([r['faiss_idx'] for r in rows], [2, 1])
        self.assertGreater(rows[0]['score'], rows[1]['score'])
        self.assertEqual(len(self.search(hits, top_k=1)[0]), 1)

    def test_empty_result_is_explained(self):
        rows, message = self.search([])
        self.assertEqual(rows, [])
        self.assertTrue(message)
        self.service.text_search = None
        rows, message = self.service.ocr_only_search('cầu')
        self.assertEqual(rows, [])
        self.assertTrue(message)


if __name__ == '__main__':
    unittest.main()

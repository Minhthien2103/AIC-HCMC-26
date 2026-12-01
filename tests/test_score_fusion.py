import ast
from contextlib import closing
from src.online_pipeline.image_prefetch import prefetch_images
import logging
import numpy as np
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch
from src.online_pipeline.query_preparation import prepare_english, prepare_chunks

from src.online_pipeline.diverse_candidates import select_diverse_indices
from src.online_pipeline.score_fusion import (
    weighted_rrf, normalized_score, unit_score, temporal_neighborhood_boost,
    score_local_video_frames,
)
from test_manual_ocr_service import namespace


def candidate(idx, score=0.5):
    return dict(faiss_idx=idx, score=score)


class FusionTests(unittest.TestCase):
    def setUp(self):
        namespace.update(prepare_english=prepare_english, prepare_chunks=prepare_chunks)
        namespace['config'].EXPANSION_WEIGHTS = [.7, .2, .1]
        namespace['config'].RRF_RANK_CONSTANT = 60

    def test_primary_branch_outweighs_both_secondary_branches(self):
        result = weighted_rrf([[candidate(1)], [candidate(2)], [candidate(2)]], [.7, .2, .1])
        self.assertEqual([c['faiss_idx'] for c in result], [1, 2])
        self.assertAlmostEqual(result[0]['score'], .7)
        self.assertAlmostEqual(result[1]['score'], .3)

    def test_theoretical_normalization_missing_and_duplicate_hits(self):
        result = weighted_rrf([[candidate(1), candidate(1)], [candidate(1)], [candidate(1)]], [.7, .2, .1])
        self.assertAlmostEqual(result[0]['score'], 1)
        self.assertEqual(weighted_rrf([[]], [.7]), [])
        single = weighted_rrf([[candidate(1), candidate(2)]], [.7, .2, .1])
        self.assertAlmostEqual(single[0]['score'], 1)
        self.assertAlmostEqual(single[1]['score'], 61 / 62)

    def test_invalid_weights_and_cosine_conversion(self):
        for weights in ([0], [-1], [float('nan')], []):
            with self.assertRaises(ValueError):
                weighted_rrf([[candidate(1)]], weights)
        for score, expected in [(-1, 0), (0, .5), (1, 1)]:
            self.assertEqual(normalized_score(candidate(1, score)), expected)

    def test_service_batches_variants_and_applies_fusion(self):
        service = namespace['SearchService'].__new__(namespace['SearchService'])
        calls = []
        service.query_preparations = {'query': {'weights': [.7, .2, .1]}}
        service.encode_query_variants = lambda q: ('vectors', ['primary', 'action', 'tags'])
        def batch(vectors, top_k):
            calls.append((vectors, top_k))
            return [[candidate(1)], [candidate(2)], [candidate(2)]]
        service.retriever = SimpleNamespace(search_batch=batch)
        namespace['config'].EXPANSION_WEIGHTS = [.7, .2, .1]
        namespace['config'].RRF_RANK_CONSTANT = 60
        result = service.retrieve_text('query', top_k=10)
        self.assertEqual(calls, [('vectors', 10)])
        self.assertEqual(result[0]['faiss_idx'], 1)

    def test_encode_keeps_separate_vectors_and_primary_for_image_blending(self):
        service = namespace['SearchService'].__new__(namespace['SearchService'])
        variants = ['A bicycle racer in yellow', 'A cyclist riding', 'cyclist, yellow']
        service.expander = SimpleNamespace(expand=lambda q: variants)
        batches = []
        def encode(texts):
            batches.append(texts)
            return [[1, 0], [0, 1], [1, 1]]
        service.encoder = SimpleNamespace(encode_text_batch=encode, text_context_length=64, text_token_count=lambda text: len(text.split()) + 2)
        vectors, texts = service.encode_query_variants('input')
        self.assertEqual(vectors, [[1, 0], [0, 1], [1, 1]])
        self.assertEqual(texts, variants)
        self.assertEqual(batches, [variants])
        self.assertEqual(service.encode_and_expand_query('input')[0], [[1, 0]])

    def test_expansion_failure_uses_single_translation_branch(self):
        service = namespace['SearchService'].__new__(namespace['SearchService'])
        def fail(query):
            raise RuntimeError('test model unavailable')
        service.expander = SimpleNamespace(expand=fail)
        service.encoder = SimpleNamespace(encode_text_batch=lambda texts: [[1, 0]] * len(texts), text_context_length=64, text_token_count=lambda text: len(text.split()) + 2)
        with patch('src.online_pipeline.query_preparation.translate_vi_to_en', return_value='A bicycle racer'), self.assertLogs('src.online_pipeline.query_preparation', level='WARNING'):
            vectors, texts = service.encode_query_variants('input')
        self.assertEqual(texts, ['A bicycle racer'])
        self.assertEqual(vectors, [[1, 0]])

    def test_image_blending_keeps_every_chunk_of_a_long_primary_query(self):
        service = namespace['SearchService'].__new__(namespace['SearchService'])
        service.expander = SimpleNamespace(expand=lambda q: ['red car. blue boat.', 'paraphrase'])
        table = {'red car.': [1.0, 0.0, 0.0], 'blue boat.': [0.0, 1.0, 0.0], 'paraphrase': [0.0, 0.0, 1.0]}
        service.encoder = SimpleNamespace(
            encode_text_batch=lambda texts: np.array([table[t] for t in texts], dtype=np.float32),
            text_context_length=2, text_token_count=lambda text: len(text.split()))
        vectors, _ = service.encode_and_expand_query('long query')
        np.testing.assert_allclose(vectors, [[2 ** -0.5, 2 ** -0.5, 0.0]], rtol=1e-5)

    def test_failed_translation_is_retried_but_success_is_cached(self):
        # The expander hands back the untranslated query when every translator fails.
        for expander_fails in (lambda q: [q], None):
            with self.subTest(expander=expander_fails is not None):
                service = namespace['SearchService'].__new__(namespace['SearchService'])
                answers = ['cậu bé', 'a boy', 'unused']
                translate = lambda q: answers.pop(0)
                service.expander = SimpleNamespace(
                    expand=lambda q: [translate(q)]) if expander_fails else None
                service.encoder = SimpleNamespace(encode_text_batch=lambda texts: list(texts),
                                                  text_context_length=64, text_token_count=lambda text: 1)
                with patch('src.online_pipeline.query_preparation.translate_vi_to_en', side_effect=translate):
                    seen = [service.encode_query_variants('cậu bé')[1] for _ in range(3)]
                self.assertEqual(seen, [['cậu bé'], ['a boy'], ['a boy']])

    def event_service(self, events):
        service = namespace['SearchService'].__new__(namespace['SearchService'])
        service.retrieve_text = lambda q, top_k=1000: events[q]
        service.format_results = lambda rows, limit: rows[:limit]
        service.retriever = SimpleNamespace()
        return service

    @staticmethod
    def at(video, fps, seconds):
        return dict(video_id=video, pts_time=float(seconds), frame_id=int(seconds * fps),
                    score=0.8, score_space='unit')

    def test_event_gaps_are_measured_in_seconds_not_frames(self):
        for names, limit in ((['a', 'b'], 50), (['a', 'b', 'c'], 60)):
            with self.subTest(events=len(names)):
                scores = {}
                for gap in (20, limit + 5):
                    events = {name: [self.at(f'V{fps}', fps, i * gap) for fps in (25, 30)]
                              for i, name in enumerate(names)}
                    result = self.event_service(events).process_multi_event_query(names)
                    scores[gap] = {r['video_id']: r['score'] for r in result}
                self.assertAlmostEqual(scores[20]['V25'], scores[20]['V30'])
                # Too far apart in seconds: no support from later events, at either frame rate.
                alone = 0.8 / 2 if len(names) == 2 else 0.8 / 3 / 3
                for video in ('V25', 'V30'):
                    self.assertAlmostEqual(scores[limit + 5][video], alone)
                    self.assertGreater(scores[20][video], alone)

    def test_in_video_rescue_triggers_on_seconds_not_frames(self):
        service = self.event_service({'a': [self.at('V', 25, 0)], 'b': [self.at('V', 25, 55)]})
        searched = []
        service.encode_query_variants = lambda q: ('vectors', ['b'])
        service.query_preparations = {'b': {'weights': [1.0]}}
        service.retriever = SimpleNamespace(
            search_in_video_batch=lambda vectors, video_id, top_k: searched.append(video_id) or [[]])
        service.process_temporal_query('a', 'b')
        self.assertEqual(searched, ['V'])

    def test_temporal_neighborhood_boost_promotes_clustered_scene_over_outlier(self):
        candidates = [
            dict(video_id='V_OUTLIER', keyframe_name='010', pts_time=10.0, score=0.50, score_space='unit'),
            dict(video_id='V_SCENE', keyframe_name='040', pts_time=40.0, score=0.46, score_space='unit'),
            dict(video_id='V_SCENE', keyframe_name='041', pts_time=41.0, score=0.45, score_space='unit'),
            dict(video_id='V_SCENE', keyframe_name='042', pts_time=42.0, score=0.44, score_space='unit'),
            dict(video_id='V_FAR', keyframe_name='090', pts_time=90.0, score=0.49, score_space='unit'),
            dict(video_id='V_FAR', keyframe_name='120', pts_time=120.0, score=0.48, score_space='unit'),
        ]
        boosted = temporal_neighborhood_boost(candidates, window_seconds=6.0, neighbor_weight=0.25, max_neighbors=2)
        self.assertEqual(boosted[0]['video_id'], 'V_SCENE')
        self.assertEqual(boosted[0]['keyframe_name'], '041')
        outlier = next(c for c in boosted if c['video_id'] == 'V_OUTLIER')
        far = next(c for c in boosted if c['video_id'] == 'V_FAR' and c['keyframe_name'] == '090')
        self.assertAlmostEqual(outlier['score'], 0.50 / 1.25)
        self.assertAlmostEqual(far['score'], 0.49 / 1.25)
        self.assertTrue(all(0.0 <= c['score'] <= 1.0 for c in boosted))

    def test_temporal_neighborhood_boost_caps_dense_neighbors_and_handles_missing_time(self):
        dense = [dict(video_id='V_DENSE', keyframe_name=f'{i:03d}', pts_time=10.0 + i * 0.1, score=0.40, score_space='unit')
                 for i in range(10)]
        sparse = [dict(video_id='V_SPARSE', keyframe_name='001', pts_time=10.0, score=0.40, score_space='unit'),
                  dict(video_id='V_SPARSE', keyframe_name='002', pts_time=10.1, score=0.40, score_space='unit'),
                  dict(video_id='V_SPARSE', keyframe_name='003', pts_time=10.2, score=0.40, score_space='unit'),
                  dict(video_id='V_NOTIME', keyframe_name='001', pts_time=None, score=0.30, score_space='unit')]
        result = temporal_neighborhood_boost(dense + sparse, window_seconds=6.0, neighbor_weight=0.25, max_neighbors=2)
        self.assertAlmostEqual(result[0]['score'],
                               next(c['score'] for c in result if c['video_id'] == 'V_SPARSE'))
        notime = next(c for c in result if c['video_id'] == 'V_NOTIME')
        self.assertAlmostEqual(notime['score'], 0.30 / 1.25)

    def test_temporal_query_rescues_missing_r2_via_local_video_search(self):
        service = namespace['SearchService'].__new__(namespace['SearchService'])
        service.query_preparations = {'event2': {'weights': [0.7, 0.2, 0.1]}}
        service.encode_query_variants = lambda q: ('vecs2', ['v1', 'v2', 'v3'])
        service.format_results = lambda rows, limit: rows[:limit]
        service.apply_ocr_boost = lambda rows, q, ocr='': rows

        r1 = [
            dict(video_id='V_BOTH_GLOBAL', keyframe_name='001', frame_id=100, pts_time=4.0, score=0.75, score_space='unit'),
            dict(video_id='V_ONLY_R1', keyframe_name='001', frame_id=100, pts_time=4.0, score=0.90, score_space='unit'),
            dict(video_id='V_LOCAL_R2', keyframe_name='001', frame_id=100, pts_time=4.0, score=0.80, score_space='unit'),
        ]
        r2 = [
            dict(video_id='V_BOTH_GLOBAL', keyframe_name='005', frame_id=200, pts_time=8.0, score=0.70, score_space='unit'),
            # Out of forward window (before frame1): should trigger local rescue check.
            dict(video_id='V_LOCAL_R2', keyframe_name='000', frame_id=50, pts_time=2.0, score=0.60, score_space='unit'),
        ]
        service.retrieve_text = lambda q, top_k=1000: r1 if q == 'event1' else r2

        searched_videos = []
        def search_in_video_batch(vecs, video_id, top_k):
            searched_videos.append(video_id)
            if video_id == 'V_LOCAL_R2':
                return [
                    [dict(video_id='V_LOCAL_R2', keyframe_name='004', frame_id=150, pts_time=6.0, score=0.25)],
                    [dict(video_id='V_LOCAL_R2', keyframe_name='004', frame_id=150, pts_time=6.0, score=0.20)],
                    [dict(video_id='V_LOCAL_R2', keyframe_name='004', frame_id=150, pts_time=6.0, score=0.20)],
                ]
            # Unrelated video has only low noise cosine <= 0.05, should not boost.
            return [
                [dict(video_id=video_id, keyframe_name='002', frame_id=120, pts_time=4.8, score=0.03)],
                [dict(video_id=video_id, keyframe_name='002', frame_id=120, pts_time=4.8, score=0.02)],
                [dict(video_id=video_id, keyframe_name='002', frame_id=120, pts_time=4.8, score=0.02)],
            ]

        service.retriever = SimpleNamespace(search_in_video_batch=search_in_video_batch)
        result = service.process_temporal_query('event1', 'event2', top_k=10)
        # V_BOTH_GLOBAL already matched global r2, so only V_ONLY_R1 and V_LOCAL_R2 needed local search.
        self.assertEqual(searched_videos, ['V_ONLY_R1', 'V_LOCAL_R2'])
        self.assertEqual([r['video_id'] for r in result], ['V_BOTH_GLOBAL', 'V_LOCAL_R2', 'V_ONLY_R1'])
        self.assertAlmostEqual(result[2]['score'], 0.45)

    def test_score_local_video_frames_filters_noise_and_bounds_score(self):
        rows = score_local_video_frames(
            [[dict(video_id='V', frame_id=1, score=0.35)], [dict(video_id='V', frame_id=1, score=0.35)]],
            [0.7, 0.3],
            scale=0.40,
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]['score'], 0.40)
        self.assertEqual(
            score_local_video_frames([[dict(video_id='V', frame_id=1, score=0.04)]], [1.0], scale=0.40),
            [],
        )


class RerankTests(unittest.TestCase):
    def test_bounded_repeatable_reranking_and_failure_preserves_retrieval(self):
        source = Path(__file__).resolve().parents[1] / 'src/online_pipeline/vlm_reranker.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'VLMReranker')
        scope = dict(closing=closing, prefetch_images=prefetch_images, select_diverse_indices=select_diverse_indices, unit_score=unit_score, time=time, logger=logging.getLogger(__name__),
                     fetch_frame_image=lambda *a, **kw: object())
        exec(compile('from __future__ import annotations\n' + ast.unparse(node), str(source), 'exec'), scope)
        reranker = scope['VLMReranker'].__new__(scope['VLMReranker'])
        reranker.model = object()
        reranker.media_base = ''
        reranker.score_single_frame = lambda *a: .8
        original = [dict(score=0.0, entity={'video': 'v', 'frame_id': '1'})]
        result = reranker.rerank_candidates(original, 'query')
        self.assertEqual(original[0]['score'], 0)
        self.assertAlmostEqual(result[0]['score'], .65 * .8)
        self.assertEqual(result, reranker.rerank_candidates(result, 'query'))
        reranker.score_single_frame = lambda *a: None
        failed = reranker.rerank_candidates(result, 'query')
        self.assertEqual(failed[0]['score'], 0)
        self.assertFalse(failed[0]['vlm_verified'])

        # Select deeper diverse candidates, score only those, retain skipped frames.
        from test_diverse_candidates import Index, frame
        index = Index([[1, 0], [1, 0], [0, 1]])
        candidates = [dict(frame(i, i), score=.8 - i * .1) for i in range(3)]
        scored = []
        def score(*args):
            scored.append(1)
            return .9
        reranker.score_single_frame = score
        diverse = reranker.rerank_candidates(candidates, 'query', top_n=2, diversity_index=index)
        self.assertEqual(len(scored), 2)
        self.assertEqual([c['id'] for c in diverse], [0, 2, 1])
        self.assertEqual([c['vlm_selected'] for c in diverse], [True, True, False])
        self.assertEqual(diverse[-1]['score'], candidates[1]['score'])
        serial = reranker.rerank_candidates(candidates, 'query', top_n=2,
                                           diversity_index=index, image_workers=1)
        self.assertEqual(diverse, serial)

    def test_resolve_support_inputs_and_apply_asr_with_mode(self):
        source = Path(__file__).resolve().parents[1] / 'src/server.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        funcs = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in {'format_support_query', 'resolve_support_inputs', 'apply_asr_with_mode'}
        ]
        scope = dict(Dict=dict, List=list, Tuple=tuple, Any=object)
        exec(compile(ast.Module(body=funcs, type_ignores=[]), str(source), 'exec'), scope)
        format_support_query = scope['format_support_query']
        resolve_support_inputs = scope['resolve_support_inputs']
        apply_asr_with_mode = scope['apply_asr_with_mode']

        self.assertEqual(format_support_query(['  ', '']), '')
        self.assertEqual(format_support_query(['Cậu bé']), 'Cậu bé')
        self.assertEqual(
            format_support_query(['Cậu bé mặc đồ dân tộc màu đỏ', '', 'Cậu bé đó đang nói về dân tộc']),
            'Event 1: Cậu bé mặc đồ dân tộc màu đỏ\nEvent 2: Cậu bé đó đang nói về dân tộc',
        )

        calls = []

        class Expander:
            def suggest_support_keywords(self, query, need_ocr=False, need_asr=False):
                calls.append((query, need_ocr, need_asr))
                return {
                    'ocr': ['HTV7'] if need_ocr else [],
                    'asr': ['gian hàng', 'lễ hội'] if need_asr else [],
                }

        class AsrSearch:
            def __init__(self, msg):
                self.msg = msg

            def boost(self, results, text):
                return results, self.msg

        service = SimpleNamespace(expander=Expander(), asr_search=AsrSearch('Không có frame ứng viên khớp ASR; giữ nguyên thứ hạng.'))

        manual = resolve_support_inputs(service, 'gian hàng HTV7', ' HTV7 ', ' múa lân ', auto_ocr=True, auto_asr=True)
        self.assertEqual(calls, [])
        self.assertEqual(manual['ocr_mode'], 'manual')
        self.assertEqual(manual['asr_mode'], 'manual')
        self.assertEqual(manual['effective_ocr'], 'HTV7')
        self.assertEqual(manual['effective_asr'], 'múa lân')

        both = resolve_support_inputs(service, 'gian hàng HTV7', '', '', auto_ocr=True, auto_asr=True)
        self.assertEqual(calls, [('gian hàng HTV7', True, True)])
        self.assertEqual(both['ocr_mode'], 'slm')
        self.assertEqual(both['asr_mode'], 'slm')
        self.assertEqual(both['effective_ocr'], 'HTV7')
        self.assertEqual(both['effective_asr'], 'gian hàng, lễ hội')

        asr_only = resolve_support_inputs(service, 'gian hàng HTV7', 'HTV7', '', auto_ocr=True, auto_asr=True)
        self.assertEqual(calls[-1], ('gian hàng HTV7', False, True))
        self.assertEqual(asr_only['ocr_mode'], 'manual')
        self.assertEqual(asr_only['asr_mode'], 'slm')

        rows = [dict(id=1)]
        self.assertEqual(
            apply_asr_with_mode(service, rows, 'gian hàng', 'slm'),
            (rows, '', 'Không có frame ứng viên khớp ASR; giữ nguyên thứ hạng.'),
        )
        self.assertEqual(
            apply_asr_with_mode(service, rows, 'gian hàng', 'manual'),
            (rows, 'Không có frame ứng viên khớp ASR; giữ nguyên thứ hạng.', ''),
        )
        missing_service = SimpleNamespace(asr_search=AsrSearch('Chưa có transcript ASR'))
        self.assertEqual(
            apply_asr_with_mode(missing_service, rows, 'gian hàng', 'slm'),
            (rows, 'Chưa có transcript ASR', ''),
        )

    def test_retrieval_engine_search_in_video_batch_caches_index_and_uses_reconstruct_batch(self):
        source = Path(__file__).resolve().parents[1] / 'src/online_pipeline/retrieval.py'
        node = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
                    if isinstance(n, ast.ClassDef) and n.name == 'RetrievalEngine')
        scope = dict(np=np, pl=object(), faiss=object(), Path=Path, os=__import__('os'), config=object())
        exec(compile('from __future__ import annotations\n' + ast.unparse(node), str(source), 'exec'), scope)

        class VideoCol:
            def __init__(self, values, counter):
                self.values = values
                self.counter = counter

            def to_list(self):
                self.counter[0] += 1
                return list(self.values)

        class SliceFrame:
            def __init__(self, rows):
                self.rows = rows

            def to_dicts(self):
                return [dict(r) for r in self.rows]

        class FakeMeta:
            def __init__(self, rows):
                self.rows = rows
                self.col_reads = [0]

            def __getitem__(self, key):
                if key == 'video_id':
                    return VideoCol([r['video_id'] for r in self.rows], self.col_reads)
                return SliceFrame([self.rows[i] for i in key])

        class FakeIndex:
            d = 2

            def __init__(self, vectors):
                self.vectors = vectors
                self.batch_calls = []

            def reconstruct_batch(self, indices):
                idx_list = [int(i) for i in indices]
                self.batch_calls.append(idx_list)
                return self.vectors[idx_list]

            def reconstruct(self, idx):
                raise AssertionError('reconstruct_batch should be used instead of scalar reconstruct')

        engine = scope['RetrievalEngine'].__new__(scope['RetrievalEngine'])
        engine.meta_df = FakeMeta([
            {'video_id': 'V1', 'frame_id': 10},
            {'video_id': 'V2', 'frame_id': 20},
            {'video_id': 'V1', 'frame_id': 30},
        ])
        engine.index = FakeIndex(np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype='float32'))

        queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype='float32')
        first = engine.search_in_video_batch(queries, 'V1', top_k=2)
        second = engine.search_in_video_batch(queries, 'V1', top_k=2)

        self.assertEqual(engine.meta_df.col_reads[0], 1)
        self.assertEqual(engine.index.batch_calls, [[0, 2], [0, 2]])
        self.assertEqual([r['frame_id'] for r in first[0]], [10, 30])
        self.assertAlmostEqual(first[0][0]['score'], 1.0, places=5)
        self.assertEqual([r['frame_id'] for r in first[1]], [30, 10])
        self.assertAlmostEqual(first[1][0]['score'], 0.8, places=5)
        self.assertEqual(first, second)


if __name__ == '__main__':
    unittest.main()

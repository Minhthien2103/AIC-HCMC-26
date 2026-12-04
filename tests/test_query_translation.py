import ast
import logging
from pathlib import Path
import unittest

from src.online_pipeline.query_translation import (looks_english,
    translation_messages, parse_translation, expansion_messages, parse_expansions,
    support_messages, parse_support_keywords,
)


class TranslationTests(unittest.TestCase):
    def test_english_input_is_preserved_even_if_model_rewrites_name(self):
        self.assertEqual(parse_translation('{"source_language":"en","translation":"A white quail"}',
                                           'A white quilin'), 'A white quilin')

    def test_context_is_only_injected_for_relevant_terms(self):
        plain = translation_messages('Một con ngựa trắng')[0]['content']
        self.assertNotIn('qilin', plain)
        self.assertNotIn('cyclist', plain)
        self.assertIn('lion-dance', translation_messages('Con lân màu trắng')[0]['content'])
        self.assertNotIn('Relevant terminology', translation_messages('Một ngôi nhà ở vùng lân cận')[0]['content'])
        self.assertIn('unicorn', translation_messages('Kỳ lân một sừng')[0]['content'])
        self.assertEqual(parse_translation('The white lân costume is dancing', 'Con lân màu trắng đang múa'),
                         'The white lion-dance costume is dancing')

    def test_primary_is_immutable_and_invalid_paraphrases_are_rejected(self):
        primary = 'A white lion-dance costume'
        prompt = expansion_messages(primary)[0]['content']
        self.assertIn('SigLIP', prompt)
        self.assertIn('paraphrase1', prompt)
        self.assertIn('paraphrase2', prompt)
        self.assertEqual(parse_expansions('["variant1", "variant2"]', primary)[0], primary)
        self.assertEqual(parse_expansions('{"paraphrase1":"one","paraphrase2":"two"}', primary),
                         [primary, 'one', 'two'])
        for response in ('["only one"]', '{"query":"bad"}', '[1, "text"]', '["", "text"]'):
            with self.assertRaises(ValueError):
                parse_expansions(response, primary)

    def test_invalid_translation_is_not_used(self):
        self.assertEqual(parse_translation('Bike rider wearing a white shirt', 'Tay đua xe đạp mặc áo trắng'),
                         'Bike rider wearing a white shirt')
        for response in ('Explanation:\nHere is the answer', '{}', '{"source_language":"vi","translation":""}',
                         '{"source_language":"unknown","translation":"a horse"}'):
            with self.assertRaises(ValueError):
                parse_translation(response, 'query')

    def test_second_call_receives_translation_only_and_cache_avoids_generation(self):
        source = Path(__file__).resolve().parents[1] / 'src/online_pipeline/query_expander.py'
        node = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
                    if isinstance(n, ast.ClassDef) and n.name == 'QueryExpander')
        scope = dict(translation_messages=translation_messages, parse_translation=parse_translation,
                     expansion_messages=expansion_messages, parse_expansions=parse_expansions,
                     looks_english=looks_english,
                     logger=logging.getLogger('translation-test'))
        exec(compile('from __future__ import annotations\n' + ast.unparse(node), str(source), 'exec'), scope)
        expander = scope['QueryExpander'].__new__(scope['QueryExpander'])
        expander.model = expander.tokenizer = object()
        expander.cache = {}
        calls = []
        def generate(messages):
            calls.append(messages)
            if len(calls) == 1:
                return '{"source_language":"vi","translation":"A white lion-dance costume"}'
            raise ValueError('malformed expansion')
        expander._generate = generate
        with self.assertLogs('translation-test', level='WARNING'):
            result = expander.expand('Con lân trắng')
        self.assertEqual(result, ['A white lion-dance costume'])
        self.assertEqual(calls[1][-1]['content'], result[0])
        self.assertEqual(expander.expand('Con lân trắng'), result)
        self.assertEqual(len(calls), 2)

        # English input skips the translation call: only the expansion prompt is generated.
        calls.clear()
        english = 'A white lion-dance costume jumps over the pole'
        with self.assertLogs('translation-test', level='WARNING'):
            self.assertEqual(expander.expand(english), [english])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], expansion_messages(english))

    def test_looks_english_is_conservative(self):
        for text in ('A white lion-dance costume jumps over the pole', 'two men wearing helmets', 'white lion dance'):
            self.assertTrue(looks_english(text), text)
        for text in ('Con lân màu trắng', 'con lan mau trang nhay qua cot', 'co the', 'lion'):
            self.assertFalse(looks_english(text), text)

    def test_support_messages_are_isolated_from_siglip_and_mode_specific(self):
        trans_text = ' '.join(m['content'] for m in translation_messages('Con lân trắng'))
        exp_text = ' '.join(m['content'] for m in expansion_messages('A white lion dance'))
        self.assertNotIn('"ocr"', trans_text)
        self.assertNotIn('"asr"', trans_text)
        self.assertNotIn('"ocr"', exp_text)
        self.assertNotIn('"asr"', exp_text)

        both = ' '.join(m['content'] for m in support_messages('Gian hàng HTV7', need_ocr=True, need_asr=True))
        ocr_only = ' '.join(m['content'] for m in support_messages('Gian hàng HTV7', need_ocr=True, need_asr=False))
        asr_only = ' '.join(m['content'] for m in support_messages('Múa lân khai hội', need_ocr=False, need_asr=True))
        self.assertIn('"ocr"', both)
        self.assertIn('"asr"', both)
        self.assertIn('"ocr"', ocr_only)
        self.assertNotIn('"asr"', ocr_only)
        self.assertIn('"asr"', asr_only)
        self.assertNotIn('"ocr"', asr_only)
        self.assertIn('SAY ALOUD', asr_only)
        self.assertIn('PLUS 2–3 closely related domain terms', asr_only)
        self.assertIn('STRICTLY FORBIDDEN', asr_only)

    def test_parse_support_keywords_dedups_caps_and_masks(self):
        raw = '{"ocr": ["HTV7", "a", "htv7", "B12", "C34", "D56"], "asr": ["múa lân", "x", "Múa lân", "lễ hội", "trống hội", "rước đèn", "khai hội"]}'
        self.assertEqual(
            parse_support_keywords(raw, need_ocr=True, need_asr=True),
            {'ocr': ['HTV7', 'B12', 'C34'], 'asr': ['múa lân', 'lễ hội', 'trống hội', 'rước đèn']},
        )
        self.assertEqual(
            parse_support_keywords(raw, need_ocr=True, need_asr=False),
            {'ocr': ['HTV7', 'B12', 'C34'], 'asr': []},
        )
        self.assertEqual(
            parse_support_keywords(raw, need_ocr=False, need_asr=True),
            {'ocr': [], 'asr': ['múa lân', 'lễ hội', 'trống hội', 'rước đèn']},
        )

    def test_suggest_support_keywords_combined_call_cache_and_fallback(self):
        source = Path(__file__).resolve().parents[1] / 'src/online_pipeline/query_expander.py'
        node = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
                    if isinstance(n, ast.ClassDef) and n.name == 'QueryExpander')
        scope = dict(translation_messages=translation_messages, parse_translation=parse_translation,
                     expansion_messages=expansion_messages, parse_expansions=parse_expansions,
                     support_messages=support_messages, parse_support_keywords=parse_support_keywords,
                     logger=logging.getLogger('translation-test'))
        exec(compile('from __future__ import annotations\n' + ast.unparse(node), str(source), 'exec'), scope)
        expander = scope['QueryExpander'].__new__(scope['QueryExpander'])
        expander.model = expander.tokenizer = object()
        expander.cache = {}
        expander.support_cache = {}
        calls = []

        def generate(messages, max_new_tokens=96):
            calls.append((messages, max_new_tokens))
            return '{"ocr": ["HTV7"], "asr": ["múa lân", "lễ hội"]}'

        expander._generate = generate
        self.assertEqual(expander.suggest_support_keywords('test', need_ocr=False, need_asr=False), {'ocr': [], 'asr': []})
        self.assertEqual(len(calls), 0)

        res = expander.suggest_support_keywords('Gian hàng HTV7 múa lân', need_ocr=True, need_asr=True)
        self.assertEqual(res, {'ocr': ['HTV7'], 'asr': ['múa lân', 'lễ hội']})
        self.assertEqual(calls[0][1], 128)
        self.assertEqual(expander.suggest_support_keywords('Gian hàng HTV7 múa lân', need_ocr=True, need_asr=True), res)
        self.assertEqual(len(calls), 1)
        expander.suggest_support_keywords('Chỉ kiểm tra ASR', need_ocr=False, need_asr=True)
        self.assertEqual(calls[1][1], 96)

        def fail_generate(messages, max_new_tokens=64):
            raise ValueError('bad json')

        expander._generate = fail_generate
        with self.assertLogs('translation-test', level='WARNING'):
            err_res = expander.suggest_support_keywords('Truy vấn khác', need_ocr=True, need_asr=False)
        self.assertEqual(err_res, {'ocr': [], 'asr': []})


if __name__ == '__main__':
    unittest.main()

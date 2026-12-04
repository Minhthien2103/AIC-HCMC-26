"""Translation instructions and strict output parsing, independent of model loading."""
import json
import re
import unicodedata


def translation_messages(query):
    normalized = unicodedata.normalize('NFC', query).casefold()
    hints = []
    # Supply only relevant definitions: unrelated examples can leak into output.
    if re.search(r'\b(con lân|múa lân|đầu lân)\b', normalized):
        hints.append('Vietnamese cultural term: con lân is a lion-dance costume/figure (qilin); múa lân is lion dancing; đầu lân is a lion-dance head. It is not a deer, horse or monkey. Do not add dancing or performers unless the input says so.')
    if 'kỳ lân' in normalized or 'kì lân' in normalized:
        hints.append('Interpret kỳ lân in context: a one-horned animal in a cartoon is a unicorn, not a lion-dance costume.')
    if 'áo dài' in normalized:
        hints.append('Áo dài is the Vietnamese ao dai dress. Do not infer the wearer is a woman unless stated.')
    if 'nón lá' in normalized:
        hints.append('Nón lá means Vietnamese conical hat. Preserve holding versus wearing.')
    system = (
        'Translate INTO ENGLISH ONLY. Never translate English into Vietnamese. '
        'You are a translator, not a scene description generator. '
        'Identify the SOURCE language and translate its exact meaning into natural English. '
        'Preserve subjects, colors, counts, actions, negation, spatial relationships and who does what. '
        'Do not add settings, objects, gender or actions. Translate idioms in context, not word by word. '
        'For English input, copy the input exactly; do not correct names or unfamiliar words. '
        'Return exactly one JSON object: {"source_language":"vi or en or other","translation":"English text"}. '
        'source_language identifies the USER INPUT language, not the output language. '
        'If input is English, source_language MUST be en and translation MUST equal the input.'
    )
    if hints:
        system += '\nRelevant terminology:\n' + '\n'.join(hints)
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': 'Source text (translate INTO ENGLISH):\n' + query}]


_ENGLISH_STRONG = frozenset((
    'is are of and with wearing holding standing sitting walking his her their people person woman '
    'while from there who white black red blue green yellow').split())
_ENGLISH_WEAK = frozenset('the a an in on at to man men two three'.split())


def looks_english(query):
    """True only for plain-ASCII text with clear English words, so it can skip the translation call.

    Vietnamese typed without diacritics shares short words such as "the", "a", "to";
    those count only in pairs. Anything uncertain still goes through the translator.
    """
    if not query.isascii():
        return False
    words = re.findall(r"[a-z]+", query.lower())
    strong = sum(word in _ENGLISH_STRONG for word in words)
    weak = sum(word in _ENGLISH_WEAK for word in words)
    return strong >= 1 or weak >= 2


def parse_json_output(text):
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    return json.loads(text)


def parse_translation(text, original):
    try:
        value = parse_json_output(text)
    except ValueError:
        # Some valid translations are emitted as a plain sentence despite the
        # JSON instruction. Accept one bare line, not broken JSON or explanations.
        plain = text.strip()
        if (not plain or '\n' in plain or any(c in plain for c in '{}[]<>:')
                or not re.search(r'[A-Za-z]', plain)):
            raise ValueError('Malformed translation output')
        return normalize_cultural_terms(plain, original)
    if not isinstance(value, dict) or value.get('source_language') not in ('vi', 'en', 'other'):
        raise ValueError('Invalid translation language/schema')
    translated = value.get('translation')
    if not isinstance(translated, str) or not translated.strip():
        raise ValueError('Empty or invalid translation')
    # Even if the model rewrites a proper name, the English primary is preserved.
    return original.strip() if value['source_language'] == 'en' else normalize_cultural_terms(translated.strip(), original)


def normalize_cultural_terms(translated, original):
    if re.search(r'\b(con lân|múa lân|đầu lân)\b', original.casefold()):
        # Keep the established English term when the model leaves this Vietnamese
        # word inside an otherwise English translation; never replace "kỳ lân".
        translated = re.sub(r'(?<!kỳ )(?<!kì )\blân\b', 'lion-dance', translated, flags=re.IGNORECASE)
    return translated


def expansion_messages(primary):
    return [
        {'role': 'system', 'content': (
            'Given an English video-frame search query, produce two complementary visual search phrases '
            'to help a vision-language encoder (SigLIP) retrieve the exact shot.\n'
            '- "paraphrase1": A concise, direct core-scene phrase (AT MOST 10 words) focusing on WHO is doing WHAT '
            '(main subjects, core action/pose, count, spatial relation, and critical negation), stripping filler words.\n'
            '- "paraphrase2": A phrase of AT MOST 10 words listing the most distinctive visual cues present in the query '
            '(clothing colors, held objects, vehicles, props, setting/background, visible text/numbers).\n'
            'Strict rules: Preserve EVERY subject, color, count, negation and relationship. '
            'NEVER invent new objects, colors, gender, locations or actions. Do NOT alter proper names or cultural terms. '
            'If the input is already very short, keep both concise and faithful without padding. '
            'Return exactly ONE JSON object with two string values: '
            '{"paraphrase1":"core subject and action","paraphrase2":"distinctive visual cues and setting"}. '
            'Do not return arrays, multiple JSON objects, or explanations.'
        )},
        {'role': 'user', 'content': primary},
    ]


def parse_expansions(text, primary):
    values = parse_json_output(text)
    if isinstance(values, dict):
        values = [values.get('paraphrase1'), values.get('paraphrase2')]
    if not isinstance(values, list) or len(values) != 2 or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError('Expected two nonempty paraphrases')
    # The authoritative translation is never generated again by the expansion step.
    return [primary] + [v.strip() for v in values]


def support_messages(query, need_ocr=True, need_asr=True):
    """Build an isolated prompt to suggest optional OCR and/or Vietnamese ASR keywords."""
    if not need_ocr and not need_asr:
        raise ValueError('At least one of need_ocr or need_asr must be True')
    ocr_rule = (
        '- "ocr": array of up to 3 exact text strings, license plates, signage words, proper names, or IDs/numbers '
        'likely PRINTED or WRITTEN visibly inside the video frame (keep their original language/spelling, e.g. "115", '
        '"HTV7", "Bến Tre", "AMBULANCE"). NEVER include counting numbers (like "three people", "two cars") or generic nouns. '
        'Return [] if no visible text/number is implied.'
    )
    asr_rule = (
        '- "asr": array of up to 4 short spoken Vietnamese keywords WITH diacritics (1–2 words preferred, max 3 words) '
        'that a speaker or narrator would naturally SAY ALOUD in audio transcripts. '
        'Include the core spoken topic from the query PLUS 2–3 closely related domain terms commonly spoken in that context '
        '(especially around what someone "nói về / kể về / giới thiệu"). '
        'STRICTLY FORBIDDEN in "asr": visual descriptions of people/age/gender ("cậu bé", "trẻ em", "người đàn ông", "cô gái"), '
        'clothing/colors ("mặc đồ", "áo vàng", "màu đỏ"), meta/camera verbs ("đang nói", "đang đứng", "phỏng vấn"), '
        'and NEVER invent specific proper names (ethnic group names, provinces, or person names) not stated in the query. '
        'Examples: "Cô gái áo vàng phỏng vấn về ẩm thực miền Tây" -> ["ẩm thực", "miền tây", "đặc sản", "món ăn"]; '
        '"Người đàn ông mặc vest phát biểu về chuyển đổi số" -> ["chuyển đổi số", "công nghệ", "dữ liệu"]; '
        '"Xe tải màu xanh chạy trên cầu" -> []. '
        'Always output Vietnamese with diacritics even if the input query is in English, and return [] if purely visual.'
    )
    if need_ocr and need_asr:
        schema = '{"ocr":["..."],"asr":["..."]}'
        rules = f'{ocr_rule}\n{asr_rule}'
    elif need_ocr:
        schema = '{"ocr":["..."]}'
        rules = ocr_rule
    else:
        schema = '{"asr":["..."]}'
        rules = asr_rule
    system = (
        'You extract optional retrieval filter cues from a video-search query.\n'
        f'{rules}\n'
        f'Return ONLY one JSON object matching: {schema}. No markdown or explanations.'
    )
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': query}]


def _clean_keyword_list(raw, limit=3):
    if not isinstance(raw, list):
        return []
    cleaned = []
    seen = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        text = ' '.join(item.split()).strip(' ,;')
        key = text.casefold()
        if len(text) < 2 or key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def parse_support_keywords(text, need_ocr=True, need_asr=True):
    value = parse_json_output(text)
    if not isinstance(value, dict):
        raise ValueError('Support keyword output must be a JSON object')
    return {
        'ocr': _clean_keyword_list(value.get('ocr'), limit=3) if need_ocr else [],
        'asr': _clean_keyword_list(value.get('asr'), limit=4) if need_asr else [],
    }

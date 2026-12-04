"""Auditable query preparation without GPU dependencies."""
import logging
import re

from src.utils.translation import translate_vi_to_en

logger = logging.getLogger(__name__)

_SENTENCE_BOUNDARY_RE = re.compile(r"(?:\n+|(?<=[.!?])\s+)")
_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[,;:])\s+|(?<=[–—])\s+")


class QueryPreparationError(ValueError):
    pass


def prepare_english(query, expander):
    """Use main's optional expansion and translation fallback for all queries."""
    query = query.strip()
    if not query:
        return {"input": query, "source": "empty", "english": [], "warnings": []}

    variants = []
    source = "local_llm"
    if expander is not None:
        try:
            variants = expander.expand(query)
        except Exception as error:
            logger.warning("Query expansion failed for %r: %s", query, error)
    if not variants:
        source = "translator"
        try:
            translated = translate_vi_to_en(query)
            variants = [translated.strip()] if translated and translated.strip() else [query]
        except Exception as error:
            logger.warning("Translation fallback for %r: %s", query, error)
            variants = [query]
    variants = [value.strip() for value in variants if value.strip()][:3]
    # Also covers the expander's own fallback, which returns the query when translation fails.
    if variants == [query]:
        source = "original"
    return {"input": query, "source": source, "english": variants, "warnings": []}


def _split_oversized_piece(piece, count_tokens, limit):
    if count_tokens(piece) <= limit:
        return [piece]
    clauses = [part.strip() for part in _CLAUSE_BOUNDARY_RE.split(piece) if part.strip()]
    if len(clauses) > 1:
        return [sub for clause in clauses for sub in _split_oversized_piece(clause, count_tokens, limit)]
    words = piece.split()
    for word in words:
        if count_tokens(word) > limit:
            raise QueryPreparationError("Một từ trong truy vấn vượt giới hạn model. Hãy rút gọn từ đó.")
    chunks, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and count_tokens(candidate) > limit:
            chunks.append(current)
            current = word
        else:
            current = candidate
    if current:
        chunks.append(current)
    # Greedy filling leaves a tail such as "camera" that would rank frames on its own;
    # spread the words evenly over the same number of chunks when that still fits.
    size = -(-len(words) // len(chunks))
    even = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    if len(even) == len(chunks) and all(count_tokens(chunk) <= limit for chunk in even):
        return even
    return chunks


def split_for_encoder(text, count_tokens, limit):
    """Preserve every word and keep sentence/clause boundaries intact without truncation."""
    normalized = " ".join(text.split())
    if not normalized:
        return []
    if count_tokens(normalized) <= limit:
        return [normalized]
    sentences = [part.strip() for part in _SENTENCE_BOUNDARY_RE.split(normalized) if part.strip()]
    atomic = [piece for sentence in sentences for piece in _split_oversized_piece(sentence, count_tokens, limit)]
    chunks, current = [], ""
    for piece in atomic:
        candidate = f"{current} {piece}".strip()
        if current and count_tokens(candidate) > limit:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def prepare_chunks(plan, encoder, branch_weights):
    chunks, weights, primary_chunks = [], [], 0
    for index, text in enumerate(plan["english"]):
        parts = split_for_encoder(text, encoder.text_token_count, encoder.text_context_length)
        if index == 0:
            primary_chunks = len(parts)
        chunks.extend(parts)
        # A short fragment ("In the group,") carries less of the query than a full clause.
        sizes = [max(1, encoder.text_token_count(part)) for part in parts]
        weights.extend(float(branch_weights[index]) * size / sum(sizes) for size in sizes)
    warnings = list(plan["warnings"])
    if len(chunks) > len(plan["english"]):
        warnings.append("Mô tả dài đã được chia thành nhiều đoạn để giữ cả chi tiết cuối câu.")
    return dict(plan, chunks=chunks, weights=weights, warnings=warnings, primary_chunks=primary_chunks,
                token_counts=[encoder.text_token_count(text) for text in chunks],
                token_limit=encoder.text_context_length)

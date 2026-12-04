"""Segment-level scoring for multi-hint KIS, and grouping of near-duplicate results.

NumPy only. Every array is aligned with the FAISS/metadata row order, in which the
keyframes of one video are adjacent and sorted by time.
"""
import numpy as np


def event_scores(variant_scores, weights):
    """Fuse the query variants of one hint into a single score per frame.

    Each variant is standardised over the whole collection first, so a vague variant
    whose cosines are all high cannot outweigh a specific one.
    """
    scores = np.asarray(variant_scores, dtype=np.float32)
    if scores.ndim == 1:
        scores = scores[None, :]
    weights = np.asarray(list(weights)[:len(scores)], dtype=np.float32)
    if len(weights) != len(scores) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Provide one positive-sum weight per query variant")
    mean = scores.mean(axis=1, keepdims=True)
    std = scores.std(axis=1, keepdims=True)
    return ((scores - mean) / np.maximum(std, 1e-6) * (weights / weights.sum())[:, None]).sum(axis=0)


def window_max(values, video_codes, times, forward=30.0, back=5.0):
    """Best value of the same video between `back` seconds before and `forward` after each frame."""
    values = np.asarray(values, dtype=np.float32)
    out = values.copy()
    # Keyframes are about one second apart, so one row offset covers about a second.
    for offset in range(1, min(len(values), int(np.ceil(max(forward, back))) + 1)):
        gap = times[offset:] - times[:-offset]
        same = video_codes[offset:] == video_codes[:-offset]
        if offset <= np.ceil(forward):
            later = np.where(same & (gap <= forward), values[offset:], -np.inf)
            np.maximum(out[:-offset], later, out=out[:-offset])
        if offset <= np.ceil(back):
            earlier = np.where(same & (gap <= back), values[:-offset], -np.inf)
            np.maximum(out[offset:], earlier, out=out[offset:])
    return out


def segment_totals(events, video_codes, times, forward=30.0, back=5.0, later_weight=1.0):
    """Score every frame as the first hint, plus the best match of each later hint nearby.

    A later hint only needs to be relatively strong inside the window; it never has to
    reach a global top-K, and a missing hint lowers the total instead of dropping the video.
    """
    total = np.asarray(events[0], dtype=np.float32).copy()
    for event in events[1:]:
        total += later_weight * window_max(event, video_codes, times, forward, back)
    return total


def top_indices(total, top_k):
    top_k = max(0, min(int(top_k), len(total)))
    if top_k == 0:
        return np.empty(0, dtype=np.int64)
    part = np.argpartition(-total, top_k - 1)[:top_k]
    return part[np.argsort(-total[part], kind="stable")]


def group_by_segment(results, gap=10.0, max_per_video=3):
    """Put one representative per moment first; near-duplicates follow, in their old order.

    A result within `gap` seconds of an earlier representative of the same video joins it.
    A video shows at most `max_per_video` representatives. Nothing is removed.
    """
    if gap <= 0 or max_per_video < 1:
        return results
    head, tail, segments = [], [], {}
    for result in results:
        entity = result.get("entity") or {}
        video, stamp = entity.get("video"), entity.get("time")
        if not video or stamp is None:
            head.append(result)
            continue
        stamp = float(stamp)
        video_segments = segments.setdefault(video, [])
        owner = next((s for s in video_segments if abs(stamp - s["anchor"]) <= gap), None)
        if owner is not None:
            info = owner["entity"]
            info["segment_size"] += 1
            info["segment_start"] = min(info["segment_start"], stamp)
            info["segment_end"] = max(info["segment_end"], stamp)
            tail.append(result)
        elif len(video_segments) < max_per_video:
            info = dict(entity, segment_size=1, segment_start=stamp, segment_end=stamp)
            video_segments.append({"anchor": stamp, "entity": info})
            head.append(dict(result, entity=info))
        else:
            tail.append(result)
    return head + tail

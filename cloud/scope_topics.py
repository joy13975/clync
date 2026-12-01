"""Content filters for the share scope, in numpy only (no embedding model is loaded here).

A conversation is cut into segments: runs of consecutive messages, each about `SEGMENT_CHARS` of chunk
text or less (`segment_starts`). A segment is one unit vector: the mean of its chunks' stored dense
vectors, renormalised (`unit_vector`), weighted by its text size. Near-identical segments are collapsed
into one weighted item (`collapse`), the items are grouped into topics by weighted spherical k-means
(`group`), and a segment later belongs to its nearest topic unless it is far from that topic's bulk,
in which case it is a leftover (`assign`).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SEED = 0
KMEANS_RESTARTS = 5
SEED_CANDIDATES = 10
KMEANS_MAX_ITERATIONS = 100
SEGMENT_CHARS = 30_000  # about 7,500 tokens: short enough to be about one thing
UNBOUNDED = 2**31 - 1  # the last message index of a segment that runs to the end of its conversation
COLLAPSE_SIMILARITY = 0.95  # segments at least this alike are one item when grouping
MODIFIED_Z = 3.5  # the Iglewicz-Hoaglin outlier cut-off, in robust standard deviations
MAD_TO_SIGMA = 1.4826  # scales the median absolute deviation to a standard deviation for a normal spread
SPREAD_FLOOR = 0.02  # a topic of near-copies has no spread; this keeps its edge from sitting on its median
LEVEL_STEP = 0.05  # spacing of the similarity levels `similarity_levels` reports
LEVEL_COUNT = 8

Range = tuple[int, int]  # first and last message index, both included


def segment_starts(msg_idx: Sequence[int], chars: Sequence[int]) -> list[int]:
    """The first message index of each segment of one conversation.

    `msg_idx` ascends and has the messages that have chunks, `chars` their chunk text sizes. A segment
    takes whole messages until the next would take it past `SEGMENT_CHARS`, and that message opens the
    next one, so appended messages never change an earlier segment. The first segment starts at 0 and
    holds any message with no chunks around it; a message with no chunks belongs to the segment before it.
    """
    starts, used = [0], 0
    for idx, size in zip(msg_idx, chars):
        if used and used + size > SEGMENT_CHARS:
            starts.append(idx)
            used = 0
        used += size
    return starts


def segment_ranges(starts: Sequence[int]) -> list[Range]:
    return [(first, nxt - 1) for first, nxt in zip(starts, [*starts[1:], UNBOUNDED + 1])]


def merge_ranges(ranges: Sequence[Range]) -> list[Range]:
    """The ranges in order, with overlapping and touching ones joined."""
    merged: list[Range] = []
    for first, last in sorted(ranges):
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def subtract_ranges(ranges: Sequence[Range], taken: Sequence[Range]) -> list[Range]:
    """The parts of `ranges` that `taken` does not cover; both are merged and in order."""
    out: list[Range] = []
    for first, last in ranges:
        for t_first, t_last in taken:
            if t_last < first or t_first > last:
                continue
            if t_first > first:
                out.append((first, t_first - 1))
            first = t_last + 1
            if first > last:
                break
        if first <= last:
            out.append((first, last))
    return out


def unit_vector(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1; a zero row is a store error and fails loud."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not norms.all():
        raise ValueError("a segment's chunk vectors average to the zero vector")
    return vectors / norms


def weighted_centres(x: np.ndarray, weights: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Unit-length weighted mean of the rows of each label 0..k-1 (every label has a row)."""
    order = np.argsort(labels, kind="stable")
    starts = np.searchsorted(labels[order], np.arange(k))
    return unit_vector(np.add.reduceat((x * weights[:, None])[order], starts, axis=0))


def collapse(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Item number (0..items-1, heaviest first) of each unit-length row of `x`.

    A row at least `COLLAPSE_SIMILARITY` like an earlier, heavier item's first row joins that item, so
    thousands of repeats become one weighted item. Deterministic.
    """
    order = np.argsort(-weights, kind="stable")
    item = np.empty(len(x), dtype=int)
    leaders = np.empty_like(x)  # the first `count` rows are the items' first rows
    count = 0
    for start in range(0, len(x), 256):
        block = order[start : start + 256]
        known = x[block] @ leaders[:count].T
        fresh: list[int] = []  # rows that opened an item inside this block
        for j, row in enumerate(block):
            sims = known[j]
            best = sims.argmax() if len(sims) else -1
            if best >= 0 and sims[best] >= COLLAPSE_SIMILARITY:
                item[row] = best
                continue
            if fresh:
                near = x[block[fresh]] @ x[row]
                best = near.argmax()
                if near[best] >= COLLAPSE_SIMILARITY:
                    item[row] = count + best
                    continue
            item[row] = count + len(fresh)
            fresh.append(j)
        leaders[count : count + len(fresh)] = x[block[fresh]]
        count += len(fresh)
    return item


def _seed_centres(x: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Greedy k-means++ on cosine distance: plain k-means++ leaves groups without a centre at tens of topics, which Lloyd cannot fix."""
    centres = [x[rng.choice(len(x), p=weights / weights.sum())]]
    nearest = x @ centres[0]
    for _ in range(k - 1):
        pull = np.clip(1.0 - nearest, 0.0, None) * weights
        if not pull.any():
            raise ValueError("fewer distinct groups of segments than topics")
        drawn = rng.choice(len(x), size=SEED_CANDIDATES, p=pull / pull.sum())
        reach = np.maximum(nearest[:, None], x @ x[drawn].T)
        best = (weights @ reach).argmax()
        centres.append(x[drawn[best]])
        nearest = reach[:, best]
    return np.array(centres)


def _lloyd(x: np.ndarray, weights: np.ndarray, centres: np.ndarray) -> np.ndarray:
    k = len(centres)
    labels = np.full(len(x), -1)
    for _ in range(KMEANS_MAX_ITERATIONS):
        sims = x @ centres.T
        new = sims.argmax(axis=1)
        for empty in np.flatnonzero(np.bincount(new, minlength=k) == 0):
            # an empty topic takes the row farthest from its own centre
            movable = np.flatnonzero(np.bincount(new, minlength=k)[new] > 1)
            farthest = movable[np.argmin(sims[movable, new[movable]])]
            new[farthest] = empty
        if (new == labels).all():
            break
        labels = new
        centres = weighted_centres(x, weights, labels, k)
    return centres


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def group(x: np.ndarray, weights: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Group the unit-length rows of `x`, weighted by text size, into `k` topics, deterministically.

    Returns (centres, thresholds): each topic's unit-length centre and the lowest similarity to it that fits.
    """
    if not 1 <= k <= len(x):
        raise ValueError(f"cannot group {len(x)} groups of segments into {k} topics")
    rng = np.random.default_rng(SEED)
    best, best_score = None, -np.inf
    for _ in range(KMEANS_RESTARTS):
        centres = _lloyd(x, weights, _seed_centres(x, weights, k, rng))
        score = weights @ (x @ centres.T).max(axis=1)
        if score > best_score:
            best, best_score = centres, score
    nearest, similarity, _ = assign(x, best, np.full(k, -np.inf))
    if not np.bincount(nearest, minlength=k).all():
        raise RuntimeError("grouping ended with an empty topic")
    thresholds = np.empty(k)
    for j in range(k):
        member = nearest == j
        median = _weighted_median(similarity[member], weights[member])
        mad = _weighted_median(np.abs(similarity[member] - median), weights[member])
        # a row more than MODIFIED_Z robust deviations below the median is out; median and MAD ignore the outliers
        # already in the topic, so a far member cannot make a farther row fit
        thresholds[j] = median - MODIFIED_Z * max(MAD_TO_SIGMA * mad, SPREAD_FLOOR)
    return best, thresholds


def assign(x: np.ndarray, centres: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each row of `x`: its nearest topic, its similarity to that topic's centre, and whether that
    similarity reaches the topic's threshold (the row fits)."""
    sims = x @ centres.T
    nearest = sims.argmax(axis=1)
    similarity = sims[np.arange(len(x)), nearest]
    return nearest, similarity, similarity >= thresholds[nearest]


def distinct(order: np.ndarray, conversations: Sequence[str], titles: Sequence[str]) -> np.ndarray:
    """The entries of `order` that are the first of their conversation and of their title."""
    seen_conversations: set[str] = set()
    seen_titles: set[str] = set()
    kept = []
    for i in order:
        if conversations[i] in seen_conversations or titles[i] in seen_titles:
            continue
        seen_conversations.add(conversations[i])
        seen_titles.add(titles[i])
        kept.append(i)
    return np.array(kept, dtype=int)


def range_sample(order: np.ndarray, count: int) -> np.ndarray:
    """`count` entries of `order` spread evenly from its first to its last (all of them when it is no longer)."""
    if len(order) <= count:
        return order
    return order[np.unique(np.linspace(0, len(order) - 1, count).round().astype(int))]


def similarity_levels(similarities: np.ndarray) -> list[float]:
    """`LEVEL_COUNT` levels spaced `LEVEL_STEP` apart, the first at or below the highest similarity."""
    top = np.floor(similarities.max() / LEVEL_STEP) * LEVEL_STEP
    return [round(float(top - i * LEVEL_STEP), 10) for i in range(LEVEL_COUNT)]


"""A small, standard-library-only reference model for TideCache.

This is not the authors' transformer integration. It covers survivor tracking,
RoPE key re-rotation, and the DriCo active-set schedule on toy inputs.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def _validate_vector(vector: Sequence[float]) -> None:
    if not vector or len(vector) % 2:
        raise ValueError("RoPE vectors must have a positive even dimension")


def apply_rope(vector: Sequence[float], position: int, inv_freq: Sequence[float]) -> list[float]:
    """Apply pairwise RoPE rotations to an unrotated vector."""
    _validate_vector(vector)
    if len(inv_freq) * 2 != len(vector):
        raise ValueError("inv_freq must contain one frequency per vector pair")
    result = [0.0] * len(vector)
    for pair, frequency in enumerate(inv_freq):
        angle = position * frequency
        cosine, sine = math.cos(angle), math.sin(angle)
        x, y = vector[2 * pair], vector[2 * pair + 1]
        result[2 * pair] = x * cosine - y * sine
        result[2 * pair + 1] = x * sine + y * cosine
    return result


def displacement_correct(
    cached_key: Sequence[float],
    old_position: int,
    new_position: int,
    inv_freq: Sequence[float],
) -> list[float]:
    """Re-rotate a post-RoPE cached key from its snapshot slot to its new slot.

    RoPE's group identity gives R_(new-old) R_old k = R_new k. The key
    remains approximate if its non-positional hidden representation drifted.
    """
    _validate_vector(cached_key)
    if len(inv_freq) * 2 != len(cached_key):
        raise ValueError("inv_freq must contain one frequency per key pair")
    delta = new_position - old_position
    result = [0.0] * len(cached_key)
    for pair, frequency in enumerate(inv_freq):
        angle = delta * frequency
        cosine, sine = math.cos(angle), math.sin(angle)
        x, y = cached_key[2 * pair], cached_key[2 * pair + 1]
        result[2 * pair] = x * cosine - y * sine
        result[2 * pair + 1] = x * sine + y * cosine
    return result


def survivor_map(length: int) -> list[int | None]:
    """Initial snapshot map: each current token maps to its original index."""
    if length < 0:
        raise ValueError("length cannot be negative")
    return list(range(length))


def apply_edit(
    tokens: Sequence[int],
    sigma: Sequence[int | None],
    operation: str,
    position: int,
    values: Iterable[int] = (),
) -> tuple[list[int], list[int | None]]:
    """Apply one observable insert/delete/replace while tracking ancestry."""
    tokens, sigma, values = list(tokens), list(sigma), list(values)
    if len(tokens) != len(sigma):
        raise ValueError("tokens and survivor map must have equal length")
    if operation == "insert":
        if not 0 <= position <= len(tokens) or not values:
            raise ValueError("insert needs a valid position and at least one token")
        return tokens[:position] + values + tokens[position:], (
            sigma[:position] + [None] * len(values) + sigma[position:]
        )
    if operation == "delete":
        if not 0 <= position < len(tokens):
            raise ValueError("delete position is out of range")
        return tokens[:position] + tokens[position + 1 :], sigma[:position] + sigma[position + 1 :]
    if operation == "replace":
        if not 0 <= position < len(tokens) or len(values) != 1:
            raise ValueError("replace needs a valid position and exactly one token")
        tokens[position] = values[0]
        return tokens, sigma
    raise ValueError(f"unknown edit operation: {operation}")


def active_positions(
    snapshot: Sequence[int],
    current: Sequence[int],
    sigma: Sequence[int | None],
    *,
    mask_id: int,
    window: int = 0,
) -> set[int]:
    """Return DriCo's active set: changed/new, masks, deletion seams, dilated."""
    if len(current) != len(sigma):
        raise ValueError("current tokens and survivor map must have equal length")
    if window < 0:
        raise ValueError("window cannot be negative")
    anchors: set[int] = set()
    for index, (token, source) in enumerate(zip(current, sigma)):
        if source is None or not 0 <= source < len(snapshot) or snapshot[source] != token:
            anchors.add(index)
        if token == mask_id:
            anchors.add(index)
    # A gap in snapshot indices between adjacent survivors marks a deletion seam.
    for index in range(len(sigma) - 1):
        left, right = sigma[index], sigma[index + 1]
        if left is not None and right is not None and right > left + 1:
            anchors.update((index, index + 1))
    return {
        pos
        for anchor in anchors
        for pos in range(max(0, anchor - window), min(len(current), anchor + window + 1))
    }

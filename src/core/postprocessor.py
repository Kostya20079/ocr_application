"""Shared typographic and contextual post-processing for OCR engines.

Provides line-level typography estimation (x-height, cap-height, descender presence)
and homoglyph / case / digit-letter disambiguation (e.g. o/O/0, c/C, s/S, p/P, 1/l/I)
without duplicating heuristics across engines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


HOMOGLYPH_LOWER = frozenset({"c", "o", "s", "v", "w", "x", "z"})
HOMOGLYPH_UPPER = frozenset({"C", "O", "S", "V", "W", "X", "Z"})


@dataclass(frozen=True)
class LineTypography:
    """Estimated typographic metrics for a single segmented text line."""

    line_h: int
    x_height: float
    cap_height: float
    mid_h: float
    has_mixed_case: bool
    has_descenders: bool


def compute_line_typography(
    bboxes: Sequence[tuple[int, int, int, int]],
    line_h: int,
) -> LineTypography:
    """Computes x-height, cap-height, and case/descender flags for a text line.

    Args:
        bboxes: Sequence of (x, y, w, h) bounding boxes local to the line crop.
        line_h: Total pixel height of the line crop.

    Returns:
        LineTypography instance describing the line's vertical metrics.
    """
    hs = [bh for _, _, _, bh in bboxes if bh >= 5]
    if not hs:
        fallback = float(max(1, line_h) * 0.7)
        return LineTypography(
            line_h=max(1, line_h),
            x_height=fallback,
            cap_height=fallback,
            mid_h=fallback,
            has_mixed_case=False,
            has_descenders=False,
        )

    max_h = max(hs)
    letter_hs = [h for h in hs if h >= max_h * 0.45]
    if not letter_hs:
        letter_hs = hs

    min_lh = min(letter_hs)
    max_lh = max(letter_hs)
    has_mixed_case = len(letter_hs) >= 2 and (max_lh / max(1, min_lh)) >= 1.22

    if has_mixed_case:
        x_height = float(np.percentile(letter_hs, 30))
        cap_height = float(np.percentile(letter_hs, 88))
        mid_h = (x_height + cap_height) * 0.5
    else:
        med = float(np.median(letter_hs))
        x_height = med
        cap_height = med
        mid_h = med

    has_descenders = has_mixed_case and any(
        by >= line_h * 0.12 and (by + bh) >= line_h * 0.88
        for _, by, _, bh in bboxes
        if bh >= 5
    )

    return LineTypography(
        line_h=max(1, line_h),
        x_height=x_height,
        cap_height=cap_height,
        mid_h=mid_h,
        has_mixed_case=has_mixed_case,
        has_descenders=has_descenders,
    )


def disambiguate_character(
    pred: str,
    bbox: tuple[int, int, int, int],
    typo: LineTypography,
    is_word_initial: bool = False,
) -> str:
    """Disambiguates case and homoglyphs (o/O/0, c/C, p/P, punctuation) using line typography.

    Args:
        pred: Raw predicted character string.
        bbox: Character bounding box (x, y, w, h) local to the line crop.
        typo: Estimated LineTypography for the current line.
        is_word_initial: Whether this character starts a word.

    Returns:
        Disambiguated character string.
    """
    _, by, bw, bh = bbox
    lh = typo.line_h
    aspect = bw / max(1, bh)

    # 0. Tiny baseline dots/commas misclassified as letters/digits
    if bh <= max(7, int(typo.x_height * 0.62)) and bw <= max(7, int(typo.x_height * 0.62)):
        if (by + bh) >= int(lh * 0.60):
            if pred in ("o", "O", "0", ":", ";", "°") and bh <= max(6, int(typo.x_height * 0.52)):
                return "."
            if pred in ("’", "'", "‘", "}", ")", "]", "J", "9", "w") and by >= int(lh * 0.45):
                return ","

    # 1. Case & o/O/0 disambiguation for homoglyphs
    if typo.has_mixed_case:
        is_x_height = (bh < typo.mid_h) and (by >= lh * 0.10)
        is_cap_height = (bh >= typo.mid_h) and (by <= lh * 0.18)

        if pred in HOMOGLYPH_UPPER or pred in HOMOGLYPH_LOWER or pred == "0":
            if is_x_height:
                if pred == "0":
                    return "o"
                return pred.lower()
            if is_cap_height:
                if pred == "o" and aspect < 0.74:
                    return "0"
                if pred in HOMOGLYPH_LOWER:
                    return pred.upper()
                if pred == "O" and aspect < 0.70 and not is_word_initial:
                    return "0"
    else:
        # Uniform-height line (e.g. all-caps "OCR TEST" or digits "12345"):
        # Do NOT force lowercase; only use aspect ratio if O vs 0 is ambiguous
        if pred == "o" and aspect < 0.74:
            return "0"

    # 2. Descender pairs: p/P and y/Y
    if pred == "P":
        if by >= lh * 0.12 and (by + bh) >= lh * 0.82:
            return "p"
    elif pred == "p":
        if by <= lh * 0.12 and (not typo.has_descenders or (by + bh) <= lh * 0.82):
            return "P"
    elif pred == "Y":
        if by >= lh * 0.12 and (by + bh) >= lh * 0.82:
            return "y"
    elif pred == "y":
        if by <= lh * 0.12 and (not typo.has_descenders or (by + bh) <= lh * 0.82):
            return "Y"

    # 3. Punctuation disambiguation
    if pred in ("’", "'", "‘", "}"):
        return "," if by >= int(lh * 0.45) else "'"
    if pred in (":", ";") and bh <= 7 and bw <= 7 and (by + bh) >= int(lh * 0.65):
        return "."
    if pred == "+" and aspect >= 1.4 and bh <= 8:
        return "-"

    return pred


def disambiguate_line_context(raw_line: str) -> str:
    """Applies word-level and numeric-token context to disambiguate 0/O/o and 1/l/I.

    Examples:
        'fr0m' -> 'from', 'd0cument' -> 'document', '2O48' -> '2048',
        'O042' -> '0042', 'wa11' -> 'wall', 'stilI' -> 'still'.
    """
    if not raw_line:
        return raw_line

    chars = list(raw_line)
    n = len(chars)

    # If the line has mostly unambiguous uppercase letters and no unambiguous lowercase letters,
    # normalize stray lowercase homoglyphs (e.g. 'SHoRT' -> 'SHORT').
    unambig_upper = sum(1 for c in chars if c.isupper() and c not in HOMOGLYPH_UPPER)
    unambig_lower = sum(1 for c in chars if c.islower() and c not in HOMOGLYPH_LOWER)
    if unambig_upper >= 2 and unambig_lower == 0:
        for i, c in enumerate(chars):
            if c in HOMOGLYPH_LOWER:
                chars[i] = c.upper()

    # Identify token boundaries (split by spaces/hyphens/punctuation for numeric vs word checks)
    idx = 0
    while idx < n:
        if chars[idx].isspace():
            idx += 1
            continue

        # Collect contiguous non-space token
        start = idx
        while idx < n and not chars[idx].isspace():
            idx += 1
        end = idx

        # Analyze sub-tokens split by '-' or '/' (e.g. PL-2026-AZ-0042)
        sub_start = start
        for pos in range(start, end + 1):
            if pos == end or chars[pos] in ("-", "/", "(", ")", "[", "]", ",", ":", ";"):
                if pos > sub_start:
                    _disambiguate_token(chars, sub_start, pos)
                sub_start = pos + 1

    return "".join(chars)


def _disambiguate_token(chars: list[str], start: int, end: int) -> None:
    """In-place disambiguation of a single alphanumeric token [start, end)."""
    token = chars[start:end]
    # Strip trailing period if sentence-ending, keep internal decimal points
    alpha_count = sum(1 for c in token if c.isalpha() and c not in ("O", "o", "I", "l"))
    digit_count = sum(1 for c in token if c.isdigit() and c not in ("0", "1"))
    lower_count = sum(1 for c in token if c.islower() and c != "o")
    upper_count = sum(1 for c in token if c.isupper() and c not in ("O", "I"))

    is_numeric_token = digit_count > 0 and alpha_count == 0
    is_alpha_token = alpha_count > 0 and digit_count == 0

    for i in range(start, end):
        ch = chars[i]
        prev_c = chars[i - 1] if i > start else " "
        next_c = chars[i + 1] if i + 1 < end else " "

        if ch in ("O", "o"):
            if is_numeric_token or (
                (prev_c.isdigit() or next_c.isdigit()) and alpha_count == 0
            ):
                chars[i] = "0"
            elif is_alpha_token:
                if lower_count > 0 and ch == "O" and i > start:
                    chars[i] = "o"
        elif ch == "0":
            if is_alpha_token or (prev_c.isalpha() or next_c.isalpha()):
                if alpha_count > 0:
                    chars[i] = "O" if (upper_count > 0 and lower_count == 0) else "o"
        elif ch == "1":
            if is_alpha_token and (prev_c.isalpha() or next_c.isalpha()):
                chars[i] = "I" if (upper_count > 0 and lower_count == 0) else "l"
        elif ch == "I":
            if is_alpha_token and prev_c.islower() and not next_c.isalpha():
                chars[i] = "l"
            elif is_numeric_token:
                chars[i] = "1"

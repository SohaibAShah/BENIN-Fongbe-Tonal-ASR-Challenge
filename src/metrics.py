"""
Evaluation Metrics for BENIN Fongbe Tonal ASR Challenge.

Metric: Weighted Word Error Rate (WER) applied to syllables.
- Weight per utterance: w_i = sqrt(len(reference_tokens))
- Final score: sum(w_i * wer_i) / sum(w_i)
"""

from __future__ import annotations

import math
from typing import Sequence


def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Computes standard token-level edit distance (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cost = 0
            else:
                cost = 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost # substitution
            )

    return dp[n][m]


def compute_weighted_syllable_wer(
    references: list[str],
    hypotheses: list[str]
) -> float:
    """
    Computes Weighted Syllable WER.
    
    Args:
        references: List of ground-truth syllabified strings (space-separated syllables).
        hypotheses: List of predicted syllabified strings (space-separated syllables).
    
    Returns:
        Weighted WER score (float, lower is better).
    """
    total_weighted_errors = 0.0
    total_weight = 0.0

    for ref_str, hyp_str in zip(references, hypotheses):
        ref_tokens = ref_str.strip().split()
        hyp_tokens = hyp_str.strip().split()

        n_ref = len(ref_tokens)
        if n_ref == 0:
            weight = 1.0
            raw_errors = len(hyp_tokens)
            wer = float(raw_errors)
        else:
            weight = math.sqrt(n_ref)
            raw_errors = levenshtein_distance(ref_tokens, hyp_tokens)
            wer = raw_errors / n_ref

        total_weighted_errors += weight * wer
        total_weight += weight

    return total_weighted_errors / total_weight if total_weight > 0 else 0.0

#!/usr/bin/env python3
"""
Lightweight, mathematically exact Kneser-Ney Language Model builder in Python.
Exports standard ARPA format loadable by KenLM and pyctcdecode.
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
from pathlib import Path


def build_arpa(
    corpus_path: str | Path,
    output_path: str | Path,
    order: int = 3,
    discount: float = 0.75,
    min_count: int = 2,
):
    print(f"Reading corpus: {corpus_path}")
    unigram_counts = collections.Counter()
    bigram_counts = collections.Counter()
    trigram_counts = collections.Counter()
    preceding_words = collections.defaultdict(set)  # {w: set of v such that c(v, w) > 0}
    following_words_1 = collections.defaultdict(set)  # {w1: set of w2}
    following_words_2 = collections.defaultdict(set)  # {(w1, w2): set of w3}

    total_sentences = 0
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            words = line.strip().split()
            if not words:
                continue
            total_sentences += 1
            # Add sentence boundary markers
            tokens = ["<s>"] + words + ["</s>"]
            for i in range(len(tokens)):
                unigram_counts[tokens[i]] += 1
                if i >= 1:
                    w_prev, w_curr = tokens[i - 1], tokens[i]
                    bigram_counts[(w_prev, w_curr)] += 1
                    preceding_words[w_curr].add(w_prev)
                    following_words_1[w_prev].add(w_curr)
                if order >= 3 and i >= 2:
                    w_p2, w_p1, w_curr = tokens[i - 2], tokens[i - 1], tokens[i]
                    trigram_counts[(w_p2, w_p1, w_curr)] += 1
                    following_words_2[(w_p2, w_p1)].add(w_curr)

    print(f"Total sentences: {total_sentences}")
    print(f"Raw vocabulary: {len(unigram_counts)}")
    print(f"Raw bigrams: {len(bigram_counts)}")
    if order >= 3:
        print(f"Raw trigrams: {len(trigram_counts)}")

    # Prune low-frequency n-grams if min_count > 1
    if min_count > 1:
        vocab = {w for w, c in unigram_counts.items() if c >= min_count or w in ("<s>", "</s>", "<unk>")}
        bigrams = {bg: c for bg, c in bigram_counts.items() if c >= min_count and bg[0] in vocab and bg[1] in vocab}
        if order >= 3:
            trigrams = {tg: c for tg, c in trigram_counts.items() if c >= min_count and tg[0] in vocab and tg[1] in vocab and tg[2] in vocab}
        else:
            trigrams = {}
    else:
        vocab = set(unigram_counts.keys())
        bigrams = dict(bigram_counts)
        trigrams = dict(trigram_counts) if order >= 3 else {}

    vocab.add("<unk>")
    vocab.add("<s>")
    vocab.add("</s>")
    print(f"Pruned vocab: {len(vocab)}, bigrams: {len(bigrams)}, trigrams: {len(trigrams)}")

    # 1. Unigram continuation probabilities
    total_bigram_types = sum(len(preceding_words[w]) for w in vocab if w not in ("<s>", "<unk>"))
    p_unigram = {}
    for w in vocab:
        if w == "<s>":
            p_unigram[w] = -99.0
        elif w == "<unk>":
            p_unigram[w] = -10.0
        else:
            n_pre = len(preceding_words[w])
            prob = max(n_pre, 1) / max(total_bigram_types, 1)
            p_unigram[w] = math.log10(prob)

    # Unigram backoff weights: gamma(w1) = D * |{w2 : c(w1, w2) > 0}| / c(w1)
    gamma_unigram = {}
    for w in vocab:
        if w == "</s>":
            continue
        c_w = unigram_counts[w]
        n_fol = len(following_words_1[w])
        if c_w > 0 and n_fol > 0:
            gamma = (discount * n_fol) / c_w
            gamma_unigram[w] = math.log10(max(gamma, 1e-6))
        else:
            gamma_unigram[w] = 0.0

    # 2. Bigram probabilities: P(w2|w1) = max(c(w1, w2) - D, 0) / c(w1)
    p_bigram = {}
    gamma_bigram = {}
    for (w1, w2), c_bg in bigrams.items():
        c_w1 = unigram_counts[w1]
        p_bg = max(c_bg - discount, 1e-6) / max(c_w1, 1)
        p_bigram[(w1, w2)] = math.log10(p_bg)

    if order >= 3:
        for (w1, w2) in bigrams:
            if w2 == "</s>":
                continue
            c_bg = bigrams.get((w1, w2), unigram_counts[w2])
            n_fol = len(following_words_2.get((w1, w2), []))
            if c_bg > 0 and n_fol > 0:
                gamma = (discount * n_fol) / c_bg
                gamma_bigram[(w1, w2)] = math.log10(max(gamma, 1e-6))
            else:
                gamma_bigram[(w1, w2)] = 0.0

    # 3. Trigram probabilities: P(w3|w1, w2) = max(c(w1, w2, w3) - D, 0) / c(w1, w2)
    p_trigram = {}
    if order >= 3:
        for (w1, w2, w3), c_tg in trigrams.items():
            c_bg = bigram_counts.get((w1, w2), 1)
            p_tg = max(c_tg - discount, 1e-6) / max(c_bg, 1)
            p_trigram[(w1, w2, w3)] = math.log10(p_tg)

    # Write ARPA file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\\data\\\n")
        f.write(f"ngram 1={len(vocab)}\n")
        f.write(f"ngram 2={len(bigrams)}\n")
        if order >= 3:
            f.write(f"ngram 3={len(trigrams)}\n")
        f.write("\n")

        # 1-grams
        f.write("\\1-grams:\n")
        for w in sorted(vocab):
            log_p = f"{p_unigram[w]:.4f}"
            if w == "</s>":
                f.write(f"{log_p}\t{w}\n")
            else:
                log_g = f"{gamma_unigram.get(w, 0.0):.4f}"
                f.write(f"{log_p}\t{w}\t{log_g}\n")
        f.write("\n")

        # 2-grams
        f.write("\\2-grams:\n")
        for (w1, w2) in sorted(bigrams.keys()):
            log_p = f"{p_bigram[(w1, w2)]:.4f}"
            if order >= 3 and w2 != "</s>":
                log_g = f"{gamma_bigram.get((w1, w2), 0.0):.4f}"
                f.write(f"{log_p}\t{w1} {w2}\t{log_g}\n")
            else:
                f.write(f"{log_p}\t{w1} {w2}\n")
        f.write("\n")

        # 3-grams
        if order >= 3:
            f.write("\\3-grams:\n")
            for (w1, w2, w3) in sorted(trigrams.keys()):
                log_p = f"{p_trigram[(w1, w2, w3)]:.4f}"
                f.write(f"{log_p}\t{w1} {w2} {w3}\n")
            f.write("\n")

        f.write("\\end\\\n")

    print(f"ARPA LM written successfully to {output_path} ({output_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--min_count", type=int, default=2)
    args = parser.parse_args()
    build_arpa(args.corpus, args.output, args.order, min_count=args.min_count)

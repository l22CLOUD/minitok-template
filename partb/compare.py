#!/usr/bin/env python3
"""Part B: compare my Part-A tokenizer with tiktoken's cl100k_base.

Also runs my scratch BPE (bonus) on the same corpus.
tiktoken is used ONLY in this file, as the assignment allows.

Run from the repository root:
    pip install tiktoken
    python partb/compare.py
Copy the printed numbers into the report tables.
"""

import os
import sys

HERE = sys.path[0]                       # folder of this script (partb/)
sys.path.insert(0, os.path.dirname(HERE))  # repository root, so minitok can be imported

from minitok.automata import ScanError, build_token_dfa, scan
from minitok.bpe_from_scratch import count_pairs, decode, encode, merge_pair, train_bpe
from minitok.spec import load_spec

PROBES = [
    "sesquipedalian", "floccinaucinihilipilification", "naïve",   # rare words
    "compute_exponential_moving_average_with_warmup",              # long identifiers
    "getUserAccountBalanceInMinorCurrencyUnits",
    "2026", "3.14159", "1234567890",                               # numbers
    "🚀", "👍🏽", "👨‍👩‍👧", "🇧🇭",                                   # emoji
]


def part_a_tokens(dfa, spec, text):
    """Scan text with my DFA. A character the DFA cannot read becomes
    one UNKNOWN token, and scanning carries on after it."""
    tokens = []
    while text:
        try:
            for t in scan(dfa, spec, text):
                tokens.append((t.type, t.lexeme))
            break
        except ScanError as err:
            bad = err.position
            for t in scan(dfa, spec, text[:bad]):
                tokens.append((t.type, t.lexeme))
            tokens.append(("UNKNOWN", text[bad]))
            text = text[bad + 1:]
    return tokens


def train_useful_merges(corpus, limit=600):
    """Train BPE, then keep only the merges whose pair appeared at least
    twice. After that point BPE is just memorising the corpus."""
    merges = train_bpe(corpus, limit)
    tokens = list(corpus)
    for k, pair in enumerate(merges):
        if count_pairs(tokens).get(pair, 0) < 2:
            return merges[:k]
        tokens = merge_pair(tokens, pair)
    return merges


def show(piece):
    """Make spaces and newlines visible."""
    return piece.replace(" ", "·").replace("\n", "\\n")


def as_text(token_bytes):
    """tiktoken pieces are bytes. Part of an emoji is not valid UTF-8,
    so those pieces are shown as hex, e.g. <f0><9f>."""
    try:
        return token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(["<{:02x}>".format(b) for b in token_bytes])


def code_point(ch):
    return "U+" + hex(ord(ch))[2:].upper()


def print_row(name, pieces):
    shown = [show(p) for p in pieces]
    print("   {:<9}({:>2})  {}".format(name, len(pieces), " | ".join(shown)))


def main():
    with open(os.path.join(HERE, "corpus.txt"), encoding="utf-8") as f:
        corpus = f.read()
    n_bytes = len(corpus.encode("utf-8"))

    # ---- Part A
    spec = load_spec(os.path.join(HERE, "spec_partb.json"))
    dfa = build_token_dfa(spec)
    a_tokens = part_a_tokens(dfa, spec, corpus)
    unknown = [lexeme for kind, lexeme in a_tokens if kind == "UNKNOWN"]
    lexemes = set([lexeme for kind, lexeme in a_tokens])

    # ---- tiktoken (its columns stay empty if it is missing or offline)
    enc = None
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
    except Exception as err:
        print("!! tiktoken unavailable ({}); its columns are empty\n".format(type(err).__name__))

    def tk_pieces(text):
        pieces = []
        for i in enc.encode(text):
            pieces.append(as_text(enc.decode_single_token_bytes(i)))
        return pieces

    # ---- scratch BPE
    merges = train_useful_merges(corpus)
    b_tokens = encode(corpus, merges)
    assert decode(b_tokens) == corpus

    # ---- Section 1: setup
    print("=== Setup (section 1) ===")
    print("Corpus:", n_bytes, "bytes,", len(corpus), "chars,",
          len(corpus.split()), "words,", corpus.count("\n"), "lines")
    print("Part A:", len(spec.tokens), "token classes", spec.names)
    print("DFA:", len(dfa.states), "states,", len(dfa.alphabet), "input symbols")

    # ---- Table 2: whole corpus
    vocab = [len(spec.tokens), "-", len(set(corpus)) + len(merges)]
    count = [len(a_tokens), "-", len(b_tokens)]
    if enc is not None:
        ids = enc.encode(corpus)
        assert enc.decode(ids) == corpus
        vocab[1] = enc.n_vocab
        count[1] = len(ids)
    per = []
    for c in count:
        if c == "-":
            per.append("-")
        else:
            per.append("{:.2f}".format(n_bytes / c))

    fmt = "{:<14}{:>10}{:>10}{:>10}"
    print("\n=== Table 2: whole corpus ===")
    print(fmt.format("", "Part A", "tiktoken", "scratch"))
    print(fmt.format("vocabulary", vocab[0], vocab[1], vocab[2]))
    print(fmt.format("tokens", count[0], count[1], count[2]))
    print(fmt.format("bytes/token", per[0], per[1], per[2]))
    print("Part A:", len(lexemes), "distinct lexemes,", len(unknown), "UNKNOWN characters:",
          " ".join([code_point(ch) for ch in unknown]))
    print("scratch:", len(set(corpus)), "base characters +", len(merges), "merges")

    # ---- Table 3: probes
    print("\n=== Table 3: probes ===")
    for text in PROBES:
        print("'" + text + "'")
        pieces = []
        for kind, lexeme in part_a_tokens(dfa, spec, text):
            if kind == "UNKNOWN":
                pieces.append(lexeme + "(UNK)")
            else:
                pieces.append(lexeme)
        print_row("Part A", pieces)
        if enc is not None:
            print_row("tiktoken", tk_pieces(text))
        print_row("scratch", encode(text, merges))

    # ---- Bonus: Tables 5 and 6
    ranks = {}
    cl100k_first = []
    if enc is not None:
        ranks = enc._mergeable_ranks          # token bytes -> rank (merge order)
        for b in sorted(ranks, key=ranks.get):
            if len(b) >= 2:
                cl100k_first.append(as_text(b))
            if len(cl100k_first) == 10:
                break

    print("\n=== Bonus: first 10 merges ===")
    for i, (left, right) in enumerate(merges[:10]):
        theirs = "-"
        if i < len(cl100k_first):
            theirs = show(cl100k_first[i])
        print("{:>2}. '{}' + '{}' -> '{}'    cl100k: '{}'".format(
            i + 1, show(left), show(right), show(left + right), theirs))

    learned = [left + right for left, right in merges]
    crossing = [t for t in learned if len(t.split()) > 1]
    crossing.sort(key=len)
    print("\nscratch tokens that cross a word boundary:", len(crossing))
    print("longest examples:", [show(t) for t in crossing[-3:]])
    if enc is not None:
        shared = 0
        for t in learned:
            if t.encode("utf-8") in ranks:
                shared += 1
        print("scratch tokens that are also cl100k tokens:", shared, "of", len(learned))


if __name__ == "__main__":
    main()

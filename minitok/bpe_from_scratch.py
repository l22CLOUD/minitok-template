"""BONUS — Byte-Pair Encoding from scratch.

Training starts with every character as its own token, then repeatedly
joins the most frequent pair of neighbouring tokens into one new token.
Each join is recorded as a merge rule, e.g. ("t", "h") -> "th".

Ties (two pairs with the same count) go to the alphabetically smallest
pair, so training always gives the same rules for the same corpus.
"""


def train_bpe(corpus, num_merges):
    """Learn up to num_merges rules from corpus.

    Returns a list of (left, right) string pairs, in the order learned.
    Stops early if no neighbouring pairs are left to join.
    """
    tokens = list(corpus)
    merges = []

    while len(merges) < num_merges:
        counts = count_pairs(tokens)
        if not counts:
            break

        # Most frequent pair; on a tie, the alphabetically smallest one.
        best = None
        for pair, count in counts.items():
            if best is None or count > counts[best] or (count == counts[best] and pair < best):
                best = pair

        merges.append(best)
        tokens = merge_pair(tokens, best)

    return merges


def encode(text, merges):
    """Split text into tokens by applying the merge rules in training order."""
    tokens = list(text)
    for pair in merges:
        tokens = merge_pair(tokens, pair)
    return tokens


def decode(tokens):
    """Join the tokens back into the original text."""
    return "".join(tokens)


def count_pairs(tokens):
    """How many times each pair of neighbouring tokens appears."""
    counts = {}
    for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(tokens, pair):
    """Replace every non-overlapping occurrence of pair with one joined token."""
    merged = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            merged.append(pair[0] + pair[1])
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged
"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .spec import SpecError

EPS = ""  # epsilon-transition marker

# Dead state of every DFA built here. It is a real state: it never
# accepts and every symbol loops back to it, which keeps the transition
# function total. Symbols outside the alphabet also lead to it.
DEAD = -1


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        current = eps_closure(self, {self.start})
        for symbol in s:
            current = eps_closure(self, move(self, current, symbol))
            if not current:
                return False
        return len(current & self.accepts) > 0


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for symbol in s:
            state = next_state(self, state, symbol)
            if state == DEAD:
                return None
        return self.accepts.get(state)

@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    closure = set(states)
    stack = list(states)

    # A state is pushed only the first time it is seen, so EPS cycles end.
    while stack:
        state = stack.pop()
        for target in nfa.transitions.get(state, {}).get(EPS, set()):
            if target not in closure:
                closure.add(target)
                stack.append(target)
    return closure


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    label_of: NFA accept state -> token-class name.
    priority: token-class names from highest to lowest priority; when a
    DFA state contains several labeled NFA accept states, keep the label
    with the highest priority (this implements tie-breaking).
    Transitions must be total over `nfa.alphabet` (use a dead state -1 or
    omit transitions to it consistently and document your choice).
    """
    # Choice: an empty set of NFA states becomes the dead state DEAD (-1).
    # It is added to the DFA with a self-loop on every symbol.
    symbols = sorted(nfa.alphabet)
    rank = {name: index for index, name in enumerate(priority)}

    dfa = DFA(alphabet=set(nfa.alphabet), start=0)
    start_set = frozenset(eps_closure(nfa, {nfa.start}))
    state_ids = {start_set: 0}
    dfa.states.add(0)
    pending = [start_set]

    while pending:
        current = pending.pop(0)
        current_id = state_ids[current]
        dfa.transitions[current_id] = {}

        label = pick_label(current, label_of, rank)
        if label is not None:
            dfa.accepts[current_id] = label

        for symbol in symbols:
            target = frozenset(eps_closure(nfa, move(nfa, current, symbol)))
            if not target:
                dfa.transitions[current_id][symbol] = DEAD
                continue
            if target not in state_ids:
                state_ids[target] = len(state_ids)
                dfa.states.add(state_ids[target])
                pending.append(target)
            dfa.transitions[current_id][symbol] = state_ids[target]

    add_dead_state(dfa, symbols)
    return dfa

def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """

     # Imported here because regex_compiler imports this module.
    from .regex_compiler import RegexSyntaxError, compile_regex

    combined = NFA(start=0)
    combined.states.add(0)
    combined.transitions[0] = {EPS: set()}
    label_of = {}

    for token in spec.tokens:
        try:
            nfa = compile_regex(token.regex)
        except RegexSyntaxError as err:
            message = "Token '{}': {}"
            raise SpecError(message.format(token.name, err)) from err

        offset = max(combined.states) + 1
        copy_into(combined, nfa, offset)
        combined.transitions[0][EPS].add(nfa.start + offset)
        for accept in nfa.accepts:
            combined.accepts.add(accept + offset)
            label_of[accept + offset] = token.name

    return determinize(combined, label_of, spec.names)
   


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state.

    At each position: walk the DFA as far as possible, remember the last
    accepting label seen and its length; emit that Token (longest match);
    if the class has skip=true, discard instead. On no match, raise
    ScanError with the failing position. Must handle end-of-input while
    inside a token (e.g. text ending in an identifier).
    """
    skipped = set(token.name for token in spec.tokens if token.skip)
    tokens = []
    position = 0

    while position < len(text):
        label, end = longest_match(dfa, text, position)
        if label is None:
            message = "no token at position {}"
            raise ScanError(message.format(position), position)

        check_word_boundary(text, end)
        if label not in skipped:
            lexeme = text[position:end]
            tokens.append(Token(type=label, lexeme=lexeme, position=position))
        position = end

    return tokens








def move(nfa, states, symbol):
    """Returns the states reachable from states by one edge on symbol."""
    targets = set()
    for state in states:
        targets |= nfa.transitions.get(state, {}).get(symbol, set())
    return targets


def next_state(dfa, state, symbol):
    """Returns the DFA state after reading symbol, or DEAD if there is none."""
    return dfa.transitions.get(state, {}).get(symbol, DEAD)


def pick_label(nfa_states, label_of, rank):
    """Returns the highest-priority label among nfa_states, or None.
    A lower rank means a higher priority (declared earlier in the spec).
    """
    best = None
    best_rank = len(rank)
    for state in nfa_states:
        name = label_of.get(state)
        if name is None:
            continue
        name_rank = rank.get(name, len(rank))
        if best is None or name_rank < best_rank:
            best = name
            best_rank = name_rank
    return best


def add_dead_state(dfa, symbols):
    """Adds the DEAD state, looping back to itself on every symbol."""
    dfa.states.add(DEAD)
    dfa.transitions[DEAD] = {}
    for symbol in symbols:
        dfa.transitions[DEAD][symbol] = DEAD


def copy_into(target, nfa, offset):
    """Copies every state and edge of nfa into target, adding offset to
    each state number so the two NFAs never share a state.
    """
    target.alphabet |= nfa.alphabet
    for state in nfa.states:
        target.states.add(state + offset)
        edges = {}
        for symbol, targets in nfa.transitions.get(state, {}).items():
            edges[symbol] = set(t + offset for t in targets)
        target.transitions[state + offset] = edges


def longest_match(dfa, text, start):
    """Walks the DFA from text[start] until it dies or the text ends.

    Returns (label, end) for the last accepting state that was reached,
    so text[start:end] is the longest match. Returns (None, start) if no
    accepting state was reached.
    """
    state = dfa.start
    label = None
    end = start
    index = start

    while index < len(text):
        state = next_state(dfa, state, text[index])
        if state == DEAD:
            break
        index += 1
        if state in dfa.accepts:
            label = dfa.accepts[state]
            end = index

    return label, end


def is_word_char(ch):
    """Returns True for letters, digits and '_'."""
    return ch.isalnum() or ch == "_"


def check_word_boundary(text, end):
    """Raises ScanError if a token ending in a word character runs
    straight into another word character.

    This makes "9lives" an error at position 1 instead of INT "9"
    followed by IDENT "lives".
    """
    if end >= len(text):
        return
    if is_word_char(text[end - 1]) and is_word_char(text[end]):
        raise ScanError("no token at position {}".format(end), end)
   
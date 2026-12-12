
from __future__ import annotations

from dataclasses import dataclass, field

from .spec import SpecError

EPS = ""  # epsilon-transition marker

DEAD = -1


class ScanError(ValueError):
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
    skipped = set(token.name for token in spec.tokens if token.skip)
    tokens = []
    position = 0

    while position < len(text):
        label, end = longest_match(dfa, text, position)
        if label is None:
            message = "no token at position {}"
            raise ScanError(message.format(position), position)

        if label not in skipped:
            lexeme = text[position:end]
            tokens.append(Token(type=label, lexeme=lexeme, position=position))
        position = end


    return tokens



def move(nfa, states, symbol):
    targets = set()
    for state in states:
        targets |= nfa.transitions.get(state, {}).get(symbol, set())
    return targets


def next_state(dfa, state, symbol):
    return dfa.transitions.get(state, {}).get(symbol, DEAD)


def pick_label(nfa_states, label_of, rank):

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
   
    dfa.states.add(DEAD)
    dfa.transitions[DEAD] = {}
    for symbol in symbols:
        dfa.transitions[DEAD][symbol] = DEAD


def copy_into(target, nfa, offset):
    target.alphabet |= nfa.alphabet
    for state in nfa.states:
        target.states.add(state + offset)
        edges = {}
        for symbol, targets in nfa.transitions.get(state, {}).items():
            edges[symbol] = set(t + offset for t in targets)
        target.transitions[state + offset] = edges


def longest_match(dfa, text, start):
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
    return ch.isalnum() or ch == "_"


def check_word_boundary(text, end):
    if end >= len(text):
        return
    if is_word_char(text[end - 1]) and is_word_char(text[end]):
        raise ScanError("no token at position {}".format(end), end)
   
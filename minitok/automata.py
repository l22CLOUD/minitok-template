"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

  - NFA: nfa.transitions[state][symbol] -> set of states   (symbol may be EPS)
  - DFA: dfa.transitions[state][symbol] -> state           (total function)
  - dfa.accepts[state] -> token-class name, e.g. "IDENT"

Dead state: DEAD (-1) is a real, non-accepting DFA state that loops to
itself on every symbol, so the transition function is total.

The scanner uses MAXIMAL MUNCH (longest match wins); between equally long
matches, the token class declared first in the spec wins.
"""

from .spec import SpecError

EPS = ""    # epsilon-transition marker
DEAD = -1   # DFA dead state


class ScanError(ValueError):
    """No token class matches at `position` (0-based)."""

    def __init__(self, message, position):
        super().__init__(message)
        self.position = position


class NFA:
    def __init__(self, states=None, alphabet=None, transitions=None, start=0, accepts=None):
        self.states = states or set()
        self.alphabet = alphabet or set()           # never contains EPS
        self.transitions = transitions or {}
        self.start = start
        self.accepts = accepts or set()

    def simulate(self, s):
        """True if this NFA accepts s (handles EPS cycles)."""
        current = eps_closure(self, {self.start})
        for symbol in s:
            current = eps_closure(self, move(self, current, symbol))
        return len(current & self.accepts) > 0


class DFA:
    def __init__(self, states=None, alphabet=None, transitions=None, start=0, accepts=None):
        self.states = states or set()
        self.alphabet = alphabet or set()
        self.transitions = transitions or {}
        self.start = start
        self.accepts = accepts or {}

    def step(self, state, symbol):
        return self.transitions.get(state, {}).get(symbol, DEAD)

    def simulate(self, s):
        """The token-class name that accepts s, or None."""
        state = self.start
        for symbol in s:
            state = self.step(state, symbol)
        return self.accepts.get(state)


class Token:
    def __init__(self, type, lexeme, position):
        self.type = type
        self.lexeme = lexeme
        self.position = position   # 0-based offset of the lexeme's first character

    def __eq__(self, other):
        return (isinstance(other, Token) and self.type == other.type
                and self.lexeme == other.lexeme and self.position == other.position)

    def __str__(self):
        return f"Token('{self.type}', '{self.lexeme}', {self.position})"


def move(nfa, states, symbol):
    """All states reachable from `states` by one `symbol` edge."""
    targets = set()
    for state in states:
        targets |= nfa.transitions.get(state, {}).get(symbol, set())
    return targets


def eps_closure(nfa, states):
    """`states` plus everything reachable from them using only EPS edges."""
    closure = set(states)
    stack = list(states)
    while stack:
        state = stack.pop()
        for target in nfa.transitions.get(state, {}).get(EPS, set()):
            if target not in closure:   # visit each state once, so cycles end
                closure.add(target)
                stack.append(target)
    return closure


def determinize(nfa, label_of, priority):
    """Subset construction (Sipser §1.2). Each DFA state is a set of NFA states.

    label_of: NFA accept state -> token-class name.
    priority: names from highest to lowest priority; when one DFA state holds
    accepts of several classes, the highest-priority name is kept.
    """
    symbols = sorted(nfa.alphabet)
    dfa = DFA(alphabet=set(nfa.alphabet))

    # A set can't be a dict key, so each set of NFA states is stored as a sorted tuple.
    start_set = tuple(sorted(eps_closure(nfa, {nfa.start})))
    state_ids = {start_set: 0}
    to_visit = [start_set]

    for current in to_visit:   # to_visit grows while we loop over it
        state = state_ids[current]
        dfa.states.add(state)

        # Keep the label that comes first in the priority list.
        for name in priority:
            if name in (label_of.get(s) for s in current):
                dfa.accepts[state] = name
                break

        dfa.transitions[state] = {}
        for symbol in symbols:
            target = tuple(sorted(eps_closure(nfa, move(nfa, current, symbol))))
            if not target:
                dfa.transitions[state][symbol] = DEAD
                continue
            if target not in state_ids:
                state_ids[target] = len(state_ids)
                to_visit.append(target)
            dfa.transitions[state][symbol] = state_ids[target]

    dfa.states.add(DEAD)
    dfa.transitions[DEAD] = {symbol: DEAD for symbol in symbols}
    return dfa


def build_token_dfa(spec):
    """Compile every token class into one DFA.

    A new start state 0 gets an EPS edge into each class's NFA; then the
    combined NFA is determinized with spec order as priority.
    """
    # Imported here, not at the top, because regex_compiler imports this file.
    from .regex_compiler import RegexSyntaxError, compile_regex

    combined = NFA(states={0}, transitions={0: {EPS: set()}})
    label_of = {}

    for token in spec.tokens:
        try:
            nfa = compile_regex(token.regex)
        except RegexSyntaxError as err:
            raise SpecError(f"Token '{token.name}': {err}") from err

        # Shift this NFA's state numbers past the ones already used.
        offset = len(combined.states)
        for state in nfa.states:
            combined.states.add(state + offset)
            combined.transitions[state + offset] = {}
            for symbol, targets in nfa.transitions[state].items():
                combined.transitions[state + offset][symbol] = {t + offset for t in targets}
        combined.alphabet |= nfa.alphabet
        combined.transitions[0][EPS].add(nfa.start + offset)

        for accept in nfa.accepts:
            combined.accepts.add(accept + offset)
            label_of[accept + offset] = token.name

    return determinize(combined, label_of, spec.names)


def scan(dfa, spec, text):
    """Tokenize text by repeated maximal munch; skip=true classes are dropped."""
    skipped = {token.name for token in spec.tokens if token.skip}
    tokens = []
    position = 0

    while position < len(text):
        # Walk the DFA as far as possible, remembering the last accept seen.
        state, label, end = dfa.start, None, position
        for i in range(position, len(text)):
            state = dfa.step(state, text[i])
            if state == DEAD:
                break
            if state in dfa.accepts:
                label, end = dfa.accepts[state], i + 1

        if label is None:
            raise ScanError(f"no token at position {position}", position)
        if label not in skipped:
            tokens.append(Token(label, text[position:end], position))
        position = end

    return tokens
"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar (precedence: * > concatenation > |):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := any non-operator char | backslash followed by any char

In this spec '*' means ONE or more (a+), so no regex can match "".

Two steps:
  1. parse()          regex text -> tree of _Node objects
  2. compile_regex()  tree -> NFA, one (start, accept) fragment per node
"""

from .automata import EPS, NFA

SHORTHAND_CLASSES = {
    "letter": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "digit": "0123456789",
}


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


class _Node:
    """One node of the syntax tree.

    kind is 'literal' (value = the character), 'class' (value = 'letter'
    or 'digit'), or 'union' / 'concat' / 'plus' (which use children).
    """

    def __init__(self, kind, value="", children=None):
        self.kind = kind
        self.value = value
        self.children = children or []


# ---------------------------------------------------------------- 1. parse

def parse(regex):
    """Parse a regex string into a tree. Raise RegexSyntaxError on bad input."""
    if regex == "":
        raise RegexSyntaxError("Regex is empty")

    parser = _Parser(regex)
    tree = parser.parse_union()
    if parser.pos < len(regex):   # union() only stops early at a stray ')'
        raise RegexSyntaxError(f"')' at position {parser.pos} has no matching '('")
    return tree


class _Parser:
    """Recursive descent: one method per grammar rule."""

    def __init__(self, regex):
        self.regex = regex
        self.pos = 0

    def peek(self):
        """The next unread character, or None at the end."""
        if self.pos < len(self.regex):
            return self.regex[self.pos]
        return None

    def parse_union(self):
        children = [self.parse_concat()]
        while self.peek() == "|":
            self.pos += 1
            children.append(self.parse_concat())
        if len(children) == 1:
            return children[0]
        return _Node("union", children=children)

    def parse_concat(self):
        children = []
        while self.peek() not in (None, "|", ")"):
            children.append(self.parse_star())
        if not children:
            raise RegexSyntaxError(f"Empty alternative at position {self.pos} matches the empty string")
        if len(children) == 1:
            return children[0]
        return _Node("concat", children=children)

    def parse_star(self):
        node = self.parse_atom()
        while self.peek() == "*":
            self.pos += 1
            if node.kind != "plus":   # a** is the same as a*
                node = _Node("plus", children=[node])
        return node

    def parse_atom(self):
        ch = self.peek()
        start = self.pos

        if ch == "(":
            self.pos += 1
            node = self.parse_union()
            if self.peek() != ")":
                raise RegexSyntaxError(f"'(' at position {start} is never closed")
            self.pos += 1
            return node

        if ch == "*":
            raise RegexSyntaxError(f"'*' at position {start} has nothing to repeat")

        if ch == "\\":
            if start + 1 == len(self.regex):
                raise RegexSyntaxError(f"'\\' at position {start} has nothing to escape")
            self.pos += 2
            return _Node("literal", self.regex[start + 1])

        if ch == "<":
            end = self.regex.find(">", start + 1)
            word = self.regex[start + 1:end] if end != -1 else ""
            if word.isalpha():   # otherwise '<' is just a literal character
                if word not in SHORTHAND_CLASSES:
                    raise RegexSyntaxError(f"Unknown shorthand class <{word}> at position {start}")
                self.pos = end + 1
                return _Node("class", word)

        self.pos += 1
        return _Node("literal", ch)


# ------------------------------------------------------- 2. compile to NFA

def compile_regex(regex):
    """Compile a regex string to an NFA with one start and one accept state."""
    builder = _Builder()
    start, accept = builder.build(parse(regex))
    builder.nfa.start = start
    builder.nfa.accepts = {accept}
    return builder.nfa


class _Builder:
    """Thompson's construction (Sipser §1.3)."""

    def __init__(self):
        self.nfa = NFA()

    def new_state(self):
        state = len(self.nfa.states)
        self.nfa.states.add(state)
        self.nfa.transitions[state] = {}
        return state

    def add_edge(self, source, symbol, target):
        edges = self.nfa.transitions[source]
        if symbol not in edges:
            edges[symbol] = set()
        edges[symbol].add(target)
        if symbol != EPS:
            self.nfa.alphabet.add(symbol)

    def build(self, node):
        """Build the fragment for node and return its (start, accept) states."""
        if node.kind == "literal" or node.kind == "class":
            chars = SHORTHAND_CLASSES[node.value] if node.kind == "class" else node.value
            start, accept = self.new_state(), self.new_state()
            for ch in chars:
                self.add_edge(start, ch, accept)
            return start, accept

        parts = [self.build(child) for child in node.children]

        if node.kind == "concat":   # chain each part's accept to the next part's start
            for i in range(len(parts) - 1):
                self.add_edge(parts[i][1], EPS, parts[i + 1][0])
            return parts[0][0], parts[-1][1]

        if node.kind == "union":    # new start branches into every part
            start, accept = self.new_state(), self.new_state()
            for part_start, part_accept in parts:
                self.add_edge(start, EPS, part_start)
                self.add_edge(part_accept, EPS, accept)
            return start, accept

        # plus: after one match, loop back to match again.
        # There is no edge that skips the part, so it is "one or more".
        start, accept = parts[0]
        self.add_edge(accept, EPS, start)
        return start, accept

"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := any non-operator char | backslash followed by any char
               (operators: | * ( ) and backslash; see spec.py for '<')

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

from dataclasses import dataclass

from .automata import EPS, NFA, eps_closure

SHORTHAND_CLASSES = {
    "letter": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "digit": "0123456789",
}



class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:

    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus'
    value: str = ""
    children: list["_Node"] | None = None


def parse(regex: str) -> _Node:
    
    if regex == "":
        raise RegexSyntaxError("Regex is empty")

    parser = _Parser(regex)
    tree = parser.parse_union()

    # parse_union only stops early at a ')' that no '(' opened.
    if parser.peek() is not None:
        message = "')' at position {} has no matching '('"
        raise RegexSyntaxError(message.format(parser.pos))
    return tree


def compile_regex(regex: str) -> NFA:
    
    tree = parse(regex)

    builder = _Builder()
    start, accept = builder.build(tree)
    builder.nfa.start = start
    builder.nfa.accepts = {accept}

    # A starred group can repeat zero times, so the regex as a whole
    # may still match "". Tokens must be non-empty, so remove it.
    if accept in eps_closure(builder.nfa, {start}):
        return without_empty_string(builder.nfa)
    return builder.nfa


#Parser_Class
class _Parser:
    
    def __init__(self, regex):
        self.regex = regex
        self.pos = 0

    def peek(self):
        """Returns the next unread character, or None at the end."""
        if self.pos < len(self.regex):
            return self.regex[self.pos]
        return None

    def parse_union(self):
        """union := concat ('|' concat)*"""
        children = [self.parse_concat()]
        while self.peek() == "|":
            self.pos += 1
            children.append(self.parse_concat())

        if len(children) == 1:
            return children[0]
        return _Node(kind="union", children=children)

    def parse_concat(self):
        """concat := star+   (stops at '|', ')' or the end)"""
        children = []
        while self.peek() is not None and self.peek() not in "|)":
            children.append(self.parse_star())

        if not children:
            message = ("Empty alternative at position {} matches "
                       "the empty string")
            raise RegexSyntaxError(message.format(self.pos))
        if len(children) == 1:
            return children[0]
        return _Node(kind="concat", children=children)

    def parse_star(self):
    
        node = self.parse_atom()
        while self.peek() == "*":
            self.pos += 1
            if node.kind != "plus":
                node = _Node(kind="plus", children=[node])
        return node
       
    def parse_atom(self):
        
        ch = self.peek()

        if ch == "(":
            open_pos = self.pos
            self.pos += 1
            node = self.parse_union()
            if self.peek() != ")":
                message = "'(' at position {} is never closed"
                raise RegexSyntaxError(message.format(open_pos))
            self.pos += 1
            return node

        if ch == "*":
            message = "'*' at position {} has nothing to repeat"
            raise RegexSyntaxError(message.format(self.pos))

        if ch == "\\":
            return self.parse_escape()

        if ch == "<":
            node = self.parse_shorthand()
            if node is not None:
                return node

        self.pos += 1
        return _Node(kind="literal", value=ch)

    def parse_escape(self):
        
        if self.pos + 1 >= len(self.regex):
            message = "'\\' at position {} has nothing to escape"
            raise RegexSyntaxError(message.format(self.pos))

        ch = self.regex[self.pos + 1]
        self.pos += 2
        return _Node(kind="literal", value=ch)

    def parse_shorthand(self):
       
        end = self.regex.find(">", self.pos + 1)
        word = self.regex[self.pos + 1:end] if end != -1 else ""
        if not word.isalpha():
            return None

        if word not in SHORTHAND_CLASSES:
            message = "Unknown shorthand class <{}> at position {}"
            raise RegexSyntaxError(message.format(word, self.pos))
        self.pos = end + 1
        return _Node(kind="class", value=word)

#Builder_Class
class _Builder:

    def __init__(self):
        self.nfa = NFA()
        self.next_state = 0

    def new_state(self):
        
        state = self.next_state
        self.next_state += 1
        self.nfa.states.add(state)
        self.nfa.transitions[state] = {}
        return state

    def add_edge(self, source, symbol, target):
        """Adds the transition source --symbol--> target."""
        edges = self.nfa.transitions[source]
        edges.setdefault(symbol, set()).add(target)
        if symbol != EPS:
            self.nfa.alphabet.add(symbol)

    def build(self, node):
        """Returns the (start, accept) fragment for an AST node."""
        if node.kind == "literal":
            return self.build_symbols(node.value)
        if node.kind == "class":
            return self.build_symbols(SHORTHAND_CLASSES[node.value])
        if node.kind == "concat":
            return self.build_concat(node.children)
        if node.kind == "union":
            return self.build_union(node.children)
        if node.kind == "plus":
            return self.build_plus(node.children[0])
        if node.kind == "star":
            return self.build_closure(node.children[0])
        raise RegexSyntaxError("Unknown node kind '{}'".format(node.kind))

    def build_symbols(self, symbols):
        
        start = self.new_state()
        accept = self.new_state()
        for symbol in symbols:
            self.add_edge(start, symbol, accept)
        return start, accept

    def build_concat(self, children):
        
        fragments = [self.build(child) for child in children]
        for index in range(len(fragments) - 1):
            self.add_edge(fragments[index][1], EPS, fragments[index + 1][0])
        return fragments[0][0], fragments[-1][1]

    def build_union(self, children):
        
        start = self.new_state()
        accept = self.new_state()
        for child in children:
            child_start, child_accept = self.build(child)
            self.add_edge(start, EPS, child_start)
            self.add_edge(child_accept, EPS, accept)
        return start, accept

    def build_closure(self, child):

        start = self.new_state()
        accept = self.new_state()
        child_start, child_accept = self.build(child)

        self.add_edge(start, EPS, child_start)
        self.add_edge(start, EPS, accept)
        self.add_edge(child_accept, EPS, child_start)
        self.add_edge(child_accept, EPS, accept)
        return start, accept

    def build_plus(self, child):
        first_start, first_accept = self.build(child)
        rest_start, rest_accept = self.build_closure(child)
        self.add_edge(first_accept, EPS, rest_start)
        return first_start, rest_accept

def without_empty_string(nfa):
   
    size = max(nfa.states) + 1
    result = NFA(alphabet=set(nfa.alphabet), start=nfa.start)

    for state in nfa.states:
        result.states.add(state)
        result.states.add(state + size)
        result.transitions[state] = {}
        result.transitions[state + size] = {}

    for state in nfa.states:
        for symbol, targets in nfa.transitions.get(state, {}).items():
            moved = set(target + size for target in targets)
            result.transitions[state + size][symbol] = moved
            if symbol == EPS:
                result.transitions[state][EPS] = set(targets)
            else:
                result.transitions[state][symbol] = set(moved)

    result.accepts = set(accept + size for accept in nfa.accepts)
    return result

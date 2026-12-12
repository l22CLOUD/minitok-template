r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\\+|\\-|\\*|/|<|>", "skip": false}
  ]
}

(The examples above are JSON text: "\\*" in the JSON file is the two-character
regex \* after JSON decoding, and "\t" / "\n" are real tab / newline chars.)

Regex syntax (a small extension of Sipser §1.3):
  literals          any character that is not an operator ( | * ( ) \ ) stands
                    for itself, e.g. letters, digits, space, _ . + - / = < >
  \c                escape: a backslash followed by ANY character c is the
                    literal c (\* is a literal asterisk, \( a literal paren,
                    \+ and \- are simply + and -)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  <name>            '<' followed by one or more letters and then '>' is a
                    shorthand class; any name other than letter/digit is an
                    error (e.g. <word>). A '<' NOT of this form (as in "<|>"
                    or "<=") is a literal '<'.
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

KNOWN_SHORTHANDS = ("letter", "digit")

class SpecError(ValueError):
    """Raised when a token specification is invalid."""


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    How to tell them apart: a `Path` object is always a file path. A `str`
    whose first non-whitespace character is '{' is JSON text; any other
    `str` is a file path. (So "{not json" is malformed JSON -> SpecError,
    and a missing file may raise OSError or SpecError.)

    Must raise SpecError (with a helpful message) for:
      - malformed JSON
      - missing/empty "tokens" list
      - duplicate token names
      - empty regex strings
      - regexes that can match the empty string (tokens must be non-empty)
      - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
    # TODO(PART A1): implement

    data = parse_json(read_source(source))

    token_classes = []
    for entry in check_tokens_list(data):
        if not isinstance(entry, dict):
            raise SpecError("Each token entry must be an object")

        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise SpecError("Token entry must have a non-empty string 'name'")

        skip = entry.get("skip", False)
        if not isinstance(skip, bool):
            raise SpecError("Token '{}': skip must be true or false".format(name))

        token = TokenClass(name=name, regex=entry.get("regex", ""), skip=skip)
        check_regex(token.name, token.regex)
        token_classes.append(token)


    check_duplicates(token_classes)
    return TokenSpec(tokens=token_classes)


# Returns the JSON text: source itself if it starts with '{', otherwise the contents of the file it names.
def read_source(source):
    if isinstance(source, str) and source.lstrip().startswith("{"):
        return source
    with open(Path(source) , "r" , encoding="utf-8") as f:
        return f.read()


#Decodes text, turning a decoding failure into a SpecError.
def parse_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Regexes escape operators as \+ \- \* ..., which JSON does not allow.
    # Keep real JSON escapes (\" \\ \/ \b \f \n \r \t \u) and double the
    # backslash of any other escape, then try again.

    try:
        return json.loads(double_unknown_escapes(text))
    except json.JSONDecodeError as err:
        message = "Malformed JSON at line {}, column {}: {}"
        raise SpecError(message.format(err.lineno, err.colno, err.msg)) from err


def double_unknown_escapes(text):
    """Returns text with every backslash escape that JSON does not know
    written as an escaped backslash followed by that character."""
    result = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            following = text[i + 1]
            if following in '"\\/bfnrtu':
                result.append(ch + following)
            else:
                result.append("\\\\" + following)
            i += 2
        else:
            result.append(ch)
            i += 1
    return "".join(result)



def keep_or_double_escape(match):
    """Leaves a valid JSON escape alone; turns \\x into \\\\x otherwise."""
    if match.group(1) in '"\\/bfnrtu':
        return match.group(0)
    return "\\\\" + match.group(1)


#Returns the "tokens" list, which must exist and must not be empty.
def check_tokens_list(data):
    if not isinstance(data, dict) or not data.get("tokens"):
        raise SpecError('The spec needs a non-empty "tokens" list')
    return data["tokens"]


def check_regex(name, regex):
    
    if regex == "":
        raise SpecError ("Token '{}': regex is empty".format(name))
    
    open_parens = []
    expecting_atom = False
    i=0
    while i< len(regex):
        ch = regex[i]
        if ch == "\\":
            i +=2
            expecting_atom = False
            continue
        if ch == "<":
            end = regex.find(">" , i +1)
            word = regex[ i + 1:end] if end != -1 else""
            if word.isalpha():
                if word not in KNOWN_SHORTHANDS:
                    raise SpecError( "Token '{}': unknown shorthand class <{}>".format(name, word))
                i = end + 1
                expecting_atom = False
                continue
        if ch == "(":
            open_parens.append(i)
            expecting_atom = True
        elif ch == ")":
            if not open_parens:
                raise SpecError(
                    "Token '{}': ')' at position {} has no matching "
                    "'('".format(name, i))
            if expecting_atom:
                raise SpecError(
                    "Token '{}': empty group or alternative at position {} "
                    "matches the empty string".format(name, i))
            open_parens.pop()
            expecting_atom = False
        elif ch == "|":
            if expecting_atom:
                raise SpecError(
                    "Token '{}': empty alternative at position {} matches "
                    "the empty string".format(name, i))
            expecting_atom = True
        elif ch != "*":
            expecting_atom = False

        i += 1

    if open_parens:
        raise SpecError("Token '{}': '(' at position {} is never "
                        "closed".format(name, open_parens[-1]))
    if expecting_atom:
        raise SpecError("Token '{}': empty alternative at the end matches "
                        "the empty string".format(name))


#Raises SpecError if two token classes share a name.
def check_duplicates(token_classes):
    seen = set()
    for token in token_classes:
        if token.name in seen:
            raise SpecError("Duplicate token name '{}'".format(token.name))
        seen.add(token.name)

            


    
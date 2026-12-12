import json

class SpecError(ValueError):
    """Raised when a token specification is invalid."""


class TokenClass:
    def __init__(self, name, regex, skip=False):
        self.name = name
        self.regex = regex
        self.skip = skip

    def __eq__(self, other):
        return (isinstance(other, TokenClass) and self.name == other.name
                and self.regex == other.regex and self.skip == other.skip)

    def __str__(self):
        return f"TokenClass('{self.name}', '{self.regex}', {self.skip})"


class TokenSpec:
    def __init__(self, tokens=None):
        self.tokens = tokens if tokens is not None else []

    @property
    def names(self):
        return [t.name for t in self.tokens]


def load_spec(source):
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
    with open(source , "r" , encoding="utf-8") as f:
        return f.read()


#Decodes text, turning a decoding failure into a SpecError.
def parse_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    try:
        return json.loads(double_unknown_escapes(text))
    except json.JSONDecodeError as err:
        message = "Malformed JSON at line {}, column {}: {}"
        raise SpecError(message.format(err.lineno, err.colno, err.msg)) from err


def double_unknown_escapes(text):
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



#Returns the "tokens" list, which must exist and must not be empty.
def check_tokens_list(data):
    if not isinstance(data, dict) or not data.get("tokens"):
        raise SpecError('The spec needs a non-empty "tokens" list')
    return data["tokens"]


def check_regex(name, regex):
    # The regex parser already checks everything (empty regex, parentheses,
    # empty alternatives, shorthand classes), so reuse it instead of repeating it.
    # Imported here, not at the top, because automata.py imports this file.
    from .regex_compiler import RegexSyntaxError, parse
    try:
        parse(regex)
    except RegexSyntaxError as err:
        raise SpecError("Token '{}': {}".format(name, err)) from err


#Raises SpecError if two token classes share a name.
def check_duplicates(token_classes):
    seen = set()
    for token in token_classes:
        if token.name in seen:
            raise SpecError("Duplicate token name '{}'".format(token.name))
        seen.add(token.name)


    
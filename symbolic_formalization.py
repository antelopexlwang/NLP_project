from dataclasses import dataclass
from fractions import Fraction
import re


VERSION = "symbolic-v1"
DOMAINS = frozenset("Z N Q R C B".split())
CONSTANTS = frozenset({"pi", "e", "i"})
FUNCTIONS = {"abs": 1, "sqrt": 1, "cbrt": 1, "exp": 1, "ln": 1, "log": 2,
             "sin": 1, "cos": 1, "tan": 1, "asin": 1, "acos": 1, "atan": 1,
             "floor": 1, "ceil": 1, "fact": 1, "gcd": 2, "lcm": 2, "choose": 2,
             "mod": 2, "min": 2, "max": 2, "real": 1, "imag": 1, "conj": 1,
             "round": 2, "num": 1, "den": 1, "count": 1, "I": 1}
BINDERS = {"sum", "prod", "set", "forall", "exists"}
UNITS = frozenset("m cm mm km in ft yd mi s min h day L mL g kg lb deg rad USD EUR GBP C F K percent".split())
FORMS = {"integer", "fraction", "decimal", "percentage", "set", "tuple", "exact", "expression"}
UNAVAILABLE = "⊥"
TRANSLATE = {"≤": "<=", "≥": ">=", "≠": "!=", "−": "-", "×": "*", "⋅": "*", "∈": "in",
             "ℤ": "Z", "ℝ": "R", "ℕ": "N", "ℚ": "Q", "ℂ": "C", "𝔹": "B", "π": "pi",
             "∧": "&", "∨": "|", "¬": "~"}
TOKENS = re.compile(r"[ \t]+|[0-9]+(?:\.[0-9]+)?|[A-Za-z][A-Za-z0-9_]*|<=|>=|!=|[+*/^=<>(),{}\[\]:;@%&|~?\-]|[≤≥≠−×⋅∈ℤℝℕℚℂ𝔹π∧∨¬]")
NAME = re.compile(r"[A-Za-z](?:[0-9]{1,3})?(?:_[A-Za-z0-9]{1,3})?")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
COMPARISONS = {"=", "!=", "<", "<=", ">", ">="}
RESERVED = DOMAINS | CONSTANTS | set(FUNCTIONS) | BINDERS | {"in", "unit", "form", "precision"}

SYSTEM_PROMPT = """Formalize the user's mathematical problem; do not solve it. Reply with a single bare symbolic statement, one line per item, no prose, Markdown, LaTeX commands, headings, or JSON. The last line must be exactly one objective. Preserve the original feasible target projection and the requested answer type. Use explicit domains, strict inequalities, index bounds, quantifiers, operation order, sample space and law if needed. Do not import a missing assumption, infer a domain from a name, compute the answer, or replace the task with a solved equivalent.
Grammar (use ASCII): declarations first, then zero or more constraints, then exactly one objective.
- Declare each free variable: x,y in Z. Domains Z (integers), N (nonnegative integers), Q, R, C, B (0 or 1). Additional domains may be numeric sets {1,2,3}, closed intervals [0,1], or Z[0,9]. Write strict bounds as separate inequalities. Declare a in R[3] for a vector indexed 1..3, a in R[n] for a vector indexed 1..n (declare n as integer first), or f in R^R for a function R to R, with codomain written first. Use short symbols such as x, a1, x_2; constants pi,e,i are reserved. Use explicit multiplication *, powers ^, parentheses, and decimal literals or fractions.
- Constraint lines are equations/inequalities. Boolean combinations &, | and ~ only combine relations; scope explicitly with parentheses. Binders: forall(k in Z[1,n],a[k]>=0), exists(x in R,x^2=2), sum(k in Z[1,n],a[k]), prod(k in Z[1,n],a[k]), set(x in Z[0,9],x,x>=2). Set equality is allowed; define a function by equations for its values with a quantifier or a declared argument. For finite probability, use counts over explicit equiprobable outcomes, or sums with explicit normalized weights. Use weighted indicators for events, weights times values for expectation, and the ratio of joint-event weight to conditioning-event weight for conditional probability. Never assume independence or uniformity unless justified by the source. Bare P/E operators are not supported.
- Functions: abs, sqrt, cbrt, exp, ln, log(base,x), sin, cos, tan, asin, acos, atan, floor, ceil, fact, gcd, lcm, choose, mod, min, max, real, imag, conj, round(x,d), num, den, count(set), I(event). I(event) is the 0/1 indicator. No free function names except a declared function. Do not use a derived solution as an extra constraint.
- Last line: ? t, max t, or min t. A requested collection is a value, for example ? set(x in Z[0,9],x,x^2<30); a requested count can be ? count(set(x in Z[0,9],x,x^2<30)). Permit numeric/ordered tuple/set expressions. Attach optional answer annotations to the objective with ;unit=cm, ;form=fraction, or ;precision=2 (decimal places); form tokens integer,fraction,decimal,percentage,set,tuple,exact,expression. Use ^ and * or / for compound units. Supported unit symbols: m cm mm km in ft yd mi s min h day L mL g kg lb deg rad USD EUR GBP C F K percent. Preserve a requested unit or answer format only if specified. No other metadata or comments.
- If the source cannot be formalized faithfully without guessing or leaving this grammar, output the single symbol ⊥ instead. Do not abstain just because the problem is difficult or asks whether constraints are satisfiable. Do not guess or give a solution.
Example of format only:
x,y in Z
x>=0
y>=0
2*x+3*y<=17
x+y>=4
max 5*x+4*y"""

SOLVER_PROMPT = """Solve only the supplied symbolic statement. Domain lines declare free variables. Z,N,Q,R,C,B stand for integers, nonnegative integers, rationals, reals, complex numbers and {0,1}. Z[a,b] is the integer interval including endpoints. A declaration x in R[n] means a vector over R indexed 1..n; f in B^Z means a function from Z to B (codomain first). I(condition) is its 0/1 indicator. sum/prod/forall/exists(k in D,expr) bind k in domain D; set(k in D,value,condition) collects the distinct values for indices satisfying the condition. count gives cardinality. Comparisons chain conjunctively; ~(...) negates a relation; & binds more strongly than |; ^ is right-associative and binds more strongly than unary minus. The last line ?/max/min requests the value, not the optimizing argument. Do not replace a maximum by an unattained supremum, or invent missing assumptions. Read optional unit, form and precision annotations as answer formatting. Provide the result, or identify non-existence or non-uniqueness if applicable."""


class FormalizationError(ValueError):
    pass


@dataclass(frozen=True)
class Expr:
    kind: str
    value: str
    args: tuple = ()
    sort: str = "real"


@dataclass(frozen=True)
class Domain:
    base: str
    args: tuple = ()
    kind: str = "scalar"


@dataclass(frozen=True)
class Problem:
    declarations: tuple
    constraints: tuple
    mode: str
    target: Expr
    annotations: tuple

    def render(self):
        declarations = [f"{','.join(names)} in {render_domain(domain)}" for names, domain in self.declarations]
        constraints = [render_expr(expr) for expr in self.constraints]
        objective = self.mode + " " + render_expr(self.target)
        objective += "".join(f";{name}={value}" for name, value in self.annotations)
        return "\n".join([*declarations, *constraints, objective])


def lex(line):
    tokens = []
    pos = 0
    while pos < len(line):
        match = TOKENS.match(line, pos)
        if not match:
            raise FormalizationError("unsupported notation or prose")
        pos = match.end()
        value = match[0]
        if value.strip():
            tokens.append(TRANSLATE.get(value, value))
    if len(tokens) > 384 or any(len(token) > 128 for token in tokens):
        raise FormalizationError("line exceeds grammar limit")
    return tokens


def name_valid(name):
    return NAME.fullmatch(name) is not None and name not in RESERVED


NUMERIC = {"integer", "real", "complex"}
ORDERED = NUMERIC - {"complex"}
INTEGRAL_FUNCTIONS = {"floor", "ceil", "fact", "gcd", "lcm", "choose", "mod", "num", "den"}
REAL_FUNCTIONS = {"abs", "real", "imag", "cbrt", "round"}


def require_value(expr):
    if expr.sort == "relation":
        raise FormalizationError("relation is not a value")
    return expr


def require_number(expr, allowed=NUMERIC):
    if expr.sort not in allowed:
        raise FormalizationError("unexpected mathematical value type")
    return expr


def require_relation(expr):
    if expr.sort != "relation":
        raise FormalizationError("constraint must be a relation")
    return expr


def require_integer(expr):
    if expr.sort == "integer":
        return expr
    exact = literal_fraction(expr)
    if exact is None or exact.denominator != 1:
        raise FormalizationError("expected an integer expression")
    return expr


def numeric_sort(values):
    sorts = {require_number(expr).sort for expr in values}
    return "complex" if "complex" in sorts else "real" if "real" in sorts else "integer"


def domain_value_sort(domain):
    if domain.kind == "finite":
        return numeric_sort(domain.args)
    if domain.kind in {"vector", "function"}:
        return domain.kind
    return "integer" if domain.base in {"Z", "N", "B"} else "complex" if domain.base == "C" else "real"


def literal_fraction(expr):
    if expr.kind == "literal" and NUMBER.fullmatch(expr.value):
        return Fraction(expr.value)
    if expr.kind == "unary":
        value = literal_fraction(expr.args[0])
        return None if value is None else -value if expr.value == "-" else value
    if expr.kind == "binary" and expr.value == "/":
        lhs, rhs = map(literal_fraction, expr.args)
        if lhs is not None and rhs is not None and rhs != 0:
            return lhs / rhs
    return None


def call_sort(name, args):
    if name == "I":
        require_relation(args[0])
        return "integer"
    if name == "count":
        if args[0].sort != "set":
            raise FormalizationError("count requires a set")
        return "integer"
    if name in {"fact", "gcd", "lcm", "choose", "mod"}:
        for arg in args:
            require_integer(arg)
        if name == "mod" and literal_fraction(args[1]) == 0:
            raise FormalizationError("modulus must not be zero")
        return "integer"
    if name in {"min", "max", "floor", "ceil", "round", "cbrt", "num", "den"}:
        for arg in args:
            require_number(arg, ORDERED)
        if name == "round":
            require_integer(args[1])
    sort = numeric_sort(args)
    if name in INTEGRAL_FUNCTIONS:
        return "integer"
    if name in REAL_FUNCTIONS:
        return "real"
    if name in {"min", "max", "conj"}:
        return sort
    return "complex" if sort == "complex" else "real"


class Parser:
    BINARY = {"|": 1, "&": 2, "+": 4, "-": 4, "*": 5, "/": 5, "%": 5, "^": 7}

    def __init__(self, tokens, scopes):
        self.tokens = tokens
        self.offset = 0
        self.scopes = scopes
        self.depth = 0

    def peek(self):
        return self.tokens[self.offset] if self.offset < len(self.tokens) else ""

    def take(self, token=None):
        value = self.peek()
        if not value or token is not None and value != token:
            raise FormalizationError(f"expected {token or 'symbol'}")
        self.offset += 1
        return value

    def accepts(self, token):
        if self.peek() != token:
            return False
        self.take()
        return True

    def complete(self):
        if self.peek():
            raise FormalizationError("extra content after expression")

    def series(self, close, parse):
        values = [parse()]
        while self.accepts(","):
            values.append(parse())
        self.take(close)
        return tuple(values)

    def scope(self, name):
        if name not in self.scopes:
            raise FormalizationError(f"undeclared symbol: {name}")
        return self.scopes[name]

    def domain(self, bound=False):
        if self.accepts("{"):
            return Domain("", self.series("}", lambda: require_number(self.expr())), "finite")
        if self.accepts("["):
            values = self.series("]", lambda: require_number(self.expr(), ORDERED))
            if len(values) != 2:
                raise FormalizationError("interval needs two endpoints")
            return Domain("R", values, "interval")
        base = self.take()
        if base not in DOMAINS:
            raise FormalizationError("domain must be explicitly declared, not a variable value")
        if self.accepts("^"):
            argument = self.take()
            if bound or argument not in DOMAINS:
                raise FormalizationError("invalid function domain")
            return Domain(base, (argument,), "function")
        if not self.accepts("["):
            return Domain(base)
        values = self.series("]", lambda: require_number(self.expr(), ORDERED))
        if len(values) == 2 and base in {"Z", "N", "Q", "R"}:
            return Domain(base, values, "interval")
        if len(values) == 1 and not bound:
            require_integer(values[0])
            length = literal_fraction(values[0])
            if length is not None and length < 1:
                raise FormalizationError("vector length must be positive")
            return Domain(base, values, "vector")
        raise FormalizationError("invalid typed interval or vector")

    def expr(self, precedence=1):
        self.depth += 1
        if self.depth > 40:
            raise FormalizationError("symbolic nesting limit exceeded")
        try:
            left = self.atom()
            while self.peek():
                op = self.peek()
                if op in COMPARISONS and precedence <= 3:
                    operands, operators = [require_value(left)], []
                    while self.peek() in COMPARISONS:
                        operators.append(self.take())
                        right = require_value(self.expr(4))
                        prev = operands[-1]
                        if operators[-1] not in {"=", "!="}:
                            require_number(prev, ORDERED)
                            require_number(right, ORDERED)
                        elif not (prev.sort in NUMERIC and right.sort in NUMERIC
                                  or prev.sort == right.sort and prev.sort in {"set", "tuple"}):
                            raise FormalizationError("incompatible equality types")
                        operands.append(right)
                    left = Expr("compare", ":".join(operators), tuple(operands), "relation")
                elif op in self.BINARY and self.BINARY[op] >= precedence:
                    self.take()
                    priority = self.BINARY[op]
                    right = self.expr(priority if op == "^" else priority + 1)
                    if op in {"&", "|"}:
                        left = Expr("logical", op, (require_relation(left), require_relation(right)), "relation")
                    else:
                        if op == "%":
                            require_integer(left)
                            require_integer(right)
                        sort = numeric_sort((left, right))
                        if op in {"/", "%"} and literal_fraction(right) == 0:
                            raise FormalizationError("zero divisor")
                        if op == "/" and sort == "integer":
                            sort = "real"
                        if op == "^" and sort == "integer":
                            exponent = literal_fraction(right)
                            if exponent is None or exponent < 0:
                                sort = "real"
                        left = Expr("binary", op, (left, right), sort)
                else:
                    break
            return left
        finally:
            self.depth -= 1

    def atom(self):
        token = self.take()
        if token in {"+", "-"}:
            value = require_number(self.expr(6))
            return Expr("unary", token, (value,), value.sort)
        if token == "~":
            return Expr("not", token, (require_relation(self.expr(3)),), "relation")
        if token == "(":
            args = self.series(")", self.expr)
            return args[0] if len(args) == 1 else Expr("tuple", "", tuple(map(require_value, args)), "tuple")
        if token == "{":
            args = () if self.accepts("}") else self.series("}", lambda: require_value(self.expr()))
            return Expr("set", "", args, "set")
        if NUMBER.fullmatch(token) or token in CONSTANTS:
            sort = "complex" if token == "i" else "integer" if token.isascii() and token.isdigit() else "real"
            return Expr("literal", token, (), sort)
        if token in BINDERS:
            return self.binder(token)
        if token in FUNCTIONS:
            self.take("(")
            args = self.series(")", self.expr)
            if len(args) != FUNCTIONS[token]:
                raise FormalizationError(f"wrong number of arguments: {token}")
            return Expr("call", token, args, call_sort(token, args))
        if not name_valid(token):
            raise FormalizationError("expected a declared symbol or supported mathematical operator")
        domain = self.scope(token)
        if self.accepts("["):
            if domain.kind != "vector":
                raise FormalizationError("indexing requires a vector declaration")
            index = require_integer(self.expr())
            self.take("]")
            k, length = literal_fraction(index), literal_fraction(domain.args[0])
            if k is not None and (k < 1 or length is not None and k > length):
                raise FormalizationError("index out of range")
            return Expr("index", token, (index,), domain_value_sort(Domain(domain.base)))
        if self.accepts("("):
            if domain.kind != "function":
                raise FormalizationError("call requires a function declaration")
            argument = domain.args[0]
            value = self.expr()
            if argument in {"Z", "N", "B"}:
                require_integer(value)
            else:
                require_number(value, NUMERIC if argument == "C" else ORDERED)
            exact = literal_fraction(value)
            if exact is not None and (argument == "N" and exact < 0 or argument == "B" and exact not in {0, 1}):
                raise FormalizationError("function argument out of domain")
            self.take(")")
            return Expr("call", token, (value,), domain_value_sort(Domain(domain.base)))
        return Expr("symbol", token, (), domain_value_sort(domain))

    def binder(self, token):
        self.take("(")
        name = self.take()
        if not name_valid(name) or name in self.scopes:
            raise FormalizationError("invalid or shadowed bound variable")
        self.take("in")
        domain = self.domain(bound=True)
        self.take(",")
        self.scopes[name] = domain
        try:
            body = self.expr()
            if token in {"forall", "exists"}:
                args = (name, domain, require_relation(body))
                kind, sort = "quantifier", "relation"
            elif token == "set":
                self.take(",")
                args = (name, domain, require_value(body), require_relation(self.expr()))
                kind, sort = "binder", "set"
            else:
                if not (domain.kind == "finite" or domain.kind == "interval" and domain.base in {"Z", "N"}
                        or domain.kind == "scalar" and domain.base == "B"):
                    raise FormalizationError("sum/product require an explicit finite index domain")
                args = (name, domain, require_number(body))
                kind, sort = "binder", body.sort
            self.take(")")
            return Expr(kind, token, args, sort)
        finally:
            del self.scopes[name]


def render_domain(domain):
    if domain.kind == "finite":
        return "{" + ",".join(map(render_expr, domain.args)) + "}"
    if domain.kind in {"interval", "vector"}:
        return domain.base + "[" + ",".join(map(render_expr, domain.args)) + "]"
    if domain.kind == "function":
        return domain.base + "^" + domain.args[0]
    return domain.base


def render_expr(expr, minimum=1):
    kind, value, args = expr.kind, expr.value, expr.args
    if kind in {"literal", "symbol"}:
        return value
    if kind in {"binder", "quantifier"}:
        name, domain, *body = args
        return f"{value}({name} in {render_domain(domain)},{','.join(map(render_expr, body))})"
    if kind == "not":
        return f"~({render_expr(args[0])})"
    if kind == "unary":
        text = value + render_expr(args[0], 6)
        return f"({text})" if minimum > 6 else text
    if kind == "compare":
        operations = value.split(":")
        return " ".join([render_expr(args[0], 4), *(f"{op} {render_expr(arg, 4)}" for op, arg in zip(operations, args[1:]))])
    if kind in {"binary", "logical"}:
        priority = Parser.BINARY[value]
        left = render_expr(args[0], priority + (value == "^"))
        right = render_expr(args[1], priority + (value != "^"))
        text = f"{left} {value} {right}"
        return f"({text})" if minimum > priority else text
    if kind == "index":
        return f"{value}[{render_expr(args[0])}]"
    if kind == "set":
        return "{" + ",".join(map(render_expr, args)) + "}"
    return value + "(" + ",".join(map(render_expr, args)) + ")"


def annotations(tokens):
    parser = Parser(tokens, {})
    values = []
    while parser.peek():
        parser.take(";")
        name = parser.take()
        parser.take("=")
        if name == "unit":
            parts = []
            while True:
                unit = parser.take()
                if unit not in UNITS:
                    raise FormalizationError("unsupported unit")
                parts.append(unit)
                if parser.accepts("^"):
                    sign = "-" if parser.accepts("-") else ""
                    power = parser.take()
                    if not re.fullmatch(r"[0-9]{1,2}", power):
                        raise FormalizationError("invalid unit exponent")
                    parts.extend(("^", sign, power))
                if parser.peek() not in {"*", "/"}:
                    break
                parts.append(parser.take())
            value = "".join(parts)
        else:
            value = parser.take()
            if not (name == "form" and value in FORMS or name == "precision" and re.fullmatch(r"[0-9]{1,2}", value)):
                raise FormalizationError("unknown or invalid target annotation")
        if name in dict(values):
            raise FormalizationError("duplicate target annotation")
        values.append((name, value))
    return tuple(values)


def parse(text):
    if not isinstance(text, str) or not 0 < len(text) <= 16000:
        raise FormalizationError("invalid or oversized formal statement")
    if text.strip() == UNAVAILABLE:
        return None
    lines = [lex(line.strip()) for line in text.splitlines() if line.strip()]
    if not lines or len(lines) > 128 or any(not line for line in lines):
        raise FormalizationError("no formal statement or too many lines")
    final = lines.pop()
    if final[0] not in {"?", "max", "min"}:
        raise FormalizationError("final line must request a value or an extremum")
    try:
        split = final.index(";")
    except ValueError:
        split = len(final)
    scopes = {}
    declarations, constraints = [], []
    for line in lines:
        parser = Parser(line, scopes)
        if "in" in line and line[0] not in BINDERS and all(t == "," or name_valid(t) for t in line[:line.index("in")]):
            if constraints:
                raise FormalizationError("declarations must precede constraints")
            names = [parser.take()]
            while parser.accepts(","):
                names.append(parser.take())
            parser.take("in")
            domain = parser.domain()
            parser.complete()
            if len(set(names)) != len(names) or any(not name_valid(n) or n in scopes for n in names):
                raise FormalizationError("duplicate or invalid declaration")
            for name in names:
                scopes[name] = domain
            declarations.append((tuple(names), domain))
        else:
            constraints.append(require_relation(parser.expr()))
            parser.complete()
    parser = Parser(final[1:split], scopes)
    target = require_value(parser.expr())
    parser.complete()
    if final[0] != "?":
        require_number(target, ORDERED)
    formatting = annotations(final[split:])
    options = dict(formatting)
    if options.get("form") in {"set", "tuple"} and target.sort != options["form"]:
        raise FormalizationError("inconsistent objective form")
    if "precision" in options or options.get("form") in {"integer", "decimal", "percentage", "fraction"}:
        require_number(target, ORDERED)
    return Problem(tuple(declarations), tuple(constraints), final[0], target, formatting)


def canonical_statement(problem):
    statement = problem.render()
    if parse(statement) != problem:
        raise FormalizationError("rendered statement changes its symbolic structure")
    return statement


def inspect_symbolic_output(text, finish_reason="stop"):
    if finish_reason != "stop":
        return {"status": "invalid", "reason": "incomplete_generation"}
    try:
        problem = parse(text)
        if problem is None:
            return {"status": "abstain"}
        return {"status": "valid", "statement": canonical_statement(problem)}
    except FormalizationError as error:
        return {"status": "invalid", "reason": str(error)}


def messages_for(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("empty original question")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def solver_messages(statement):
    parsed = parse(statement)
    if parsed is None:
        raise FormalizationError("cannot send an unresolved problem to the solver")
    return [{"role": "system", "content": SOLVER_PROMPT}, {"role": "user", "content": canonical_statement(parsed)}]

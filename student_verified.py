from dataclasses import dataclass
from itertools import product
import re


FRAGMENT = "finite-events-v1"
RANKS = ("Ace", "2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King")
SUITS = ("clubs", "diamonds", "hearts", "spades")
WORDS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), range(21)))
NUM = r"(?:[0-9]{1,3}|" + "|".join(WORDS) + r")"
COUNT = r"(?P<count>" + NUM + r"|an?)"
DECK = r"(?:a |the )?standard (?:52[- ]card )?(?:deck|pack)(?: of (?:52 )?(?:playing )?cards)?"
COMPARE = r"(?:(at least|at most|exactly|less than|fewer than|greater than|more than|no more than|no fewer than|equal to) )?"
RELATIONS = {None: "=", "exactly": "=", "equal to": "=", "at least": ">=", "no fewer than": ">=",
             "at most": "<=", "no more than": "<=", "less than": "<", "fewer than": "<",
             "greater than": ">", "more than": ">"}
FORMS = ("common fraction", "fraction", "simplified fraction", "reduced fraction", "fraction in lowest terms",
         "percentage", "percent", "decimal", "decimal rounded to the nearest tenth",
         "decimal rounded to the nearest hundredth", "decimal rounded to the nearest thousandth")
DICE = r"(?:fair (?:six[- ]sided|6[- ]sided)|standard(?: (?:six[- ]sided|6[- ]sided))?) (?:die|dice)"


@dataclass(frozen=True)
class Law:
    kind: str
    count: int

    def outcomes(self):
        if self.kind == "card":
            return product(RANKS, SUITS)
        side = range(1, 7) if self.kind == "dice" else ("head", "tail")
        return product(side, repeat=self.count)


@dataclass(frozen=True)
class Event:
    op: str
    args: tuple

    def holds(self, outcome):
        op, args = self.op, self.args
        if op == "not":
            return not args[0].holds(outcome)
        if op == "and":
            return all(e.holds(outcome) for e in args)
        if op == "or":
            return any(e.holds(outcome) for e in args)
        if op == "rank":
            return outcome[0] == args[0]
        if op == "suit":
            return outcome[1] == args[0]
        if op == "color":
            return (outcome[1] in {"diamonds", "hearts"}) == (args[0] == "red")
        if op == "face_card":
            return outcome[0] in {"Jack", "Queen", "King"}
        if op == "parity":
            return sum(outcome) % 2 == args[0]
        if op == "multiple":
            return sum(outcome) % args[0] == 0
        if op == "compare_sides":
            return compare(outcome[0], args[0], outcome[1])
        if op == "sum":
            return compare(sum(outcome), *args)
        if op == "count":
            return compare(outcome.count(args[0]), *args[1:])
        if op == "max_multiplicity":
            return compare(max(outcome.count(v) for v in outcome), *args)
        if op == "coin_balance":
            return compare(outcome.count("head"), args[0], outcome.count("tail"))
        raise ValueError("Unknown finite event")

    def describe(self):
        op, args = self.op, self.args
        if op == "not":
            return f"NOT ({args[0].describe()})"
        if op in {"and", "or"}:
            return f"({args[0].describe()}) {op.upper()} ({args[1].describe()})"
        if op in {"rank", "suit", "color"}:
            if op == "color":
                group = "{hearts, diamonds}" if args[0] == "red" else "{clubs, spades}"
                return f"suit belongs to {group}"
            return f"{op} = {args[0]}"
        if op == "face_card":
            return "rank belongs to {Jack, Queen, King}"
        if op == "parity":
            return f"the sum of the rolled values is {'odd' if args[0] else 'even'}"
        if op == "multiple":
            return f"the sum of the rolled values is divisible by {args[0]}"
        if op == "compare_sides":
            return f"X1 {args[0]} X2"
        if op == "sum":
            return f"the sum of the rolled values {args[0]} {args[1]}"
        if op == "count":
            return f"count of indices i satisfying (Xi = {args[0]}) {args[1]} {args[2]}"
        if op == "max_multiplicity":
            return f"the largest count of any single rolled value {args[0]} {args[1]}"
        if op == "coin_balance":
            return f"the number of heads {args[0]} the number of tails"
        raise ValueError("Unknown finite event")


@dataclass(frozen=True)
class Compiled:
    law: Law
    event: Event
    answer_form: str | None

    def model(self):
        if self.law.kind == "card":
            objects = ["one sampled card, identified by its rank and suit", "event E"]
            domains = ["rank belongs to {" + ", ".join(RANKS) + "}",
                       "suit belongs to {" + ", ".join(SUITS) + "}"]
            law_relation = "Each of the 52 rank-suit pairs is equally likely; exactly one card is drawn."
        else:
            n = self.law.count
            kind = "die outcomes" if self.law.kind == "dice" else "coin outcomes"
            sides = "{1, 2, 3, 4, 5, 6}" if self.law.kind == "dice" else "{head, tail}"
            variables = ", ".join(f"X{i}" for i in range(1, n + 1))
            objects = [f"{kind}: {variables}, indexed in the stated or labeled order", "event E"]
            domains = [f"Each of {variables} belongs to {sides}."]
            law_relation = (f"X1 is uniformly distributed over {sides}." if n == 1 else
                            f"The {n} outcomes are independently and uniformly sampled from {sides}.")
        target = "Find P(E)."
        if self.answer_form:
            target = f"Find P(E). Required answer form: {self.answer_form}."
        return {"objects_and_variables": objects,
                "domains_and_ranges": domains,
                "relations_and_constraints": [law_relation, f"E holds if and only if {self.event.describe()}."],
                "objective": [target]}


def compare(left, relation, right):
    if relation == "=":
        return left == right
    if relation == "<":
        return left < right
    if relation == ">":
        return left > right
    if relation == "<=":
        return left <= right
    if relation == ">=":
        return left >= right
    raise ValueError("Unknown comparison")


def number(text):
    if text in {"a", "an"}:
        return 1
    return WORDS[text] if text in WORDS else int(text)


def plain(question):
    question = question.casefold().replace("’", "'").replace("‑", "-").replace("–", "-")
    def atom(match):
        value = match[1].strip()
        if re.fullmatch(r"[0-9]{1,3}", value):
            return value
        suit = re.fullmatch(r"\{?\\(clubsuit|diamondsuit|heartsuit|spadesuit)\}?", value)
        return suit[1].replace("suit", "s") if suit else match[0]
    return " ".join(re.sub(r"\$([^$]+)\$", atom, question).split())


def deck(text):
    return re.fullmatch(DECK, text) is not None


def parse_law(text):
    text = text.strip()
    random_card = re.fullmatch(r"(?:a|one|a single) card (?:is )?(?:(?:drawn|selected|chosen|picked) (?:uniformly )?at random|randomly (?:drawn|selected|chosen|picked)) from (.+)", text)
    if random_card and deck(random_card[1]):
        return Law("card", 1)
    patterns = {
        "dice": (
            rf"{COUNT} (?:independent )?{DICE} (?:are |is )?(?:rolled|thrown)(?: independently)?(?: once)?",
            rf"(?:you |we )?(?:roll|throw) {COUNT} (?:independent )?{DICE}(?: independently)?(?: once)?",
            rf"(?:a|one) {DICE} (?:is )?(?:rolled|thrown) {COUNT} times(?: independently)?",
            rf"{COUNT} (?:independent )?rolls of (?:a|one) {DICE}",
        ),
        "coin": (
            rf"(?:a|one) (?:fair|unbiased) coin (?:is )?(?:flipped|tossed) {COUNT} times(?: independently)?",
            rf"(?:you |we )?(?:flip|toss) (?:a|one) (?:fair|unbiased) coin {COUNT} times(?: independently)?",
            rf"{COUNT} (?:independent )?(?:fair|unbiased) coins? (?:are |is )?(?:flipped|tossed)(?: independently)?(?: once)?",
        ),
    }
    for kind, alternatives in patterns.items():
        for pattern in alternatives:
            match = re.fullmatch(pattern, text)
            if match is None:
                continue
            count = number(match["count"])
            if 1 <= count <= (5 if kind == "dice" else 12) and (
                    count == 1 or re.search(r"\bindependent(?:ly)?\b", text)):
                return Law(kind, count)
    return None


def parse_card_atom(text):
    text = re.sub(r"^(?:an?|the) ", "", text)
    if text in {"red", "black", "red card", "black card"}:
        return Event("color", (text.split()[0],))
    if text == "face card":
        return Event("face_card", ())
    for suit in SUITS:
        if text in {suit, suit[:-1], f"{suit[:-1]} card", f"card of {suit}"}:
            return Event("suit", (suit,))
    ranks = {rank.casefold(): rank for rank in RANKS}
    ranks.update({k: str(v) for k, v in WORDS.items() if 2 <= v <= 10})
    ranks.update(dict(zip("ajqk", ("Ace", "Jack", "Queen", "King"))))
    rank, separator, suit_text = text.partition(" of ")
    if rank not in ranks:
        return None
    event = Event("rank", (ranks[rank],))
    if not separator:
        return event
    return Event("and", (event, Event("suit", (suit_text,)))) if suit_text in SUITS else None


def parse_card_event(text):
    text = re.sub(r"^(?:(?:the |a )?card (?:drawn |selected )?(?:is|will be)|(?:randomly )?(?:drawing|selecting|choosing|getting)) ", "", text)
    return parse_card_predicate(text)


def parse_card_predicate(text):
    if text in {"red or black", "black or red"}:
        return Event("or", (Event("color", ("red",)), Event("color", ("black",))))
    if text.startswith("neither ") and " nor " in text:
        first, second = text[8:].split(" nor ", 1)
        a, b = parse_card_atom(first), parse_card_atom(second)
        return Event("not", (Event("or", (a, b)),)) if a and b else None
    either = text.startswith("either ")
    text = text.removeprefix("either ")
    inclusive = bool(re.search(r"(?: \(or both\)|,? or both)$", text))
    text = re.sub(r"(?: \(or both\)|,? or both)$", "", text)
    for op in ("or", "and"):
        first, separator, second = text.partition(f" {op} ")
        if separator:
            if inclusive and op != "or":
                return None
            a, b = parse_card_atom(first), parse_card_atom(second)
            if a is None or b is None:
                return None
            if either and (op != "or" or (not inclusive and any(a.holds(x) and b.holds(x) for x in Law("card", 1).outcomes()))):
                return None
            return Event(op, (a, b))
    if inclusive or either:
        return None
    if text.startswith("not "):
        result = parse_card_atom(text[4:])
        return Event("not", (result,)) if result else None
    return parse_card_atom(text)


def parse_dice_event(text, count):
    text = re.sub(r"^(?:you (?:roll|get|obtain) |rolling |getting |obtaining )", "", text)
    quantity = (r"(?:the )?sum(?: of (?:the )?(?:(?:two |three |four |five )?(?:numbers|faces|values)"
                r"(?: rolled| shown| on the dice| showing on the dice)?|(?:two |three |four |five )?(?:rolls|dice|outcomes|results)|all (?:the )?dice))?")
    sum_count = re.match(r"(?:the )?sum of (?:the )?(two|three|four|five) ", text)
    if sum_count and number(sum_count[1]) != count:
        return None
    match = re.fullmatch(rf"(?:a (?:sum|total) of |{quantity} (?:is |equals |will be )?){COMPARE}({NUM})", text)
    if match:
        return Event("sum", (RELATIONS[match[1]], number(match[2])))
    match = re.fullmatch(rf"{quantity} (?:is|will be) (even|odd)", text)
    if match:
        return Event("parity", (int(match[1] == "odd"),))
    match = re.fullmatch(rf"{quantity} (?:is|will be) (?:divisible by|a multiple of) ({NUM})", text)
    if match and number(match[1]) > 0:
        return Event("multiple", (number(match[1]),))
    match = re.fullmatch(rf"{COMPARE}({NUM}|an?) (?:of the )?(?:dice|die|faces|rolls) (?:show|shows|come up|comes up|is|are) (?:an? )?({NUM})", text)
    if match and 1 <= number(match[3]) <= 6:
        if match[1] is None and count > 1:
            return None
        return Event("count", (number(match[3]), RELATIONS[match[1]], number(match[2])))
    match = re.fullmatch(rf"{COMPARE}({NUM}) (?:of the )?(?:dice|faces|rolls) (?:match|are (?:the same|equal)|show the same (?:value|number))", text)
    if match and 2 <= number(match[2]) <= count and (match[1] == "at least" or match[1] == "exactly" and count <= 3):
        return Event("max_multiplicity", (RELATIONS[match[1]], number(match[2])))
    if count >= 2 and re.fullmatch(r"(?:all (?:the )?(?:dice|faces|rolls)|both (?:dice|faces|rolls)) (?:match|show the same (?:value|number)|are (?:the same|equal))", text):
        return Event("max_multiplicity", ("=", count)) if not text.startswith("both") or count == 2 else None
    if re.fullmatch(r"(?:all (?:the )?(?:dice|faces|rolls)(?: show| have)? (?:are )?(?:different|distinct)(?: (?:numbers|values))?|no two (?:dice|rolls|faces) (?:match|are the same))", text):
        return Event("max_multiplicity", ("=", 1))
    if count == 2:
        if re.fullmatch(r"(?:doubles|the (?:two )?(?:dice|rolls|numbers) (?:match|are (?:equal|the same)|show the same number))", text):
            return Event("compare_sides", ("=",))
        if re.fullmatch(r"the (?:first|1st) (?:die|roll) (?:is|shows a (?:number|value)) (?:greater|larger|higher) than the (?:second|2nd)(?: (?:die|roll))?", text):
            return Event("compare_sides", (">",))
    if count == 1:
        match = re.fullmatch(rf"(?:the (?:die|number|roll) (?:shows|is) |rolling )?(?:a |an )?({NUM})(?: is rolled)?", text)
        if match and 1 <= number(match[1]) <= 6:
            return Event("count", (number(match[1]), "=", 1))
        if re.fullmatch(r"(?:an? )?(even|odd) (?:number|result)(?: is rolled)?", text):
            return Event("parity", (int("odd" in text),))
    return None


def parse_coin_event(text, count):
    text = re.sub(r"^(?:you (?:get|obtain|flip|toss) |getting |obtaining |flipping |tossing )", "", text)
    match = re.fullmatch(rf"{COMPARE}({NUM}|an?) (head|tail)s?(?: (?:occur|are flipped|are tossed))?", text)
    if match:
        if match[1] is None and count > 1:
            return None
        return Event("count", (match[3], RELATIONS[match[1]], number(match[2])))
    match = re.fullmatch(r"(?:all (?:the )?(?:coins|flips|tosses) (?:land|are|show|come up) |all )(heads|tails)", text)
    if match:
        return Event("count", (match[1][:-1], "=", count))
    match = re.fullmatch(r"no (heads|tails)(?: (?:occur|are flipped|are tossed))?", text)
    if match:
        return Event("count", (match[1][:-1], "=", 0))
    if text in {"the same number of heads and tails", "equal numbers of heads and tails", "the number of heads equals the number of tails"}:
        return Event("coin_balance", ("=",))
    if text in {"more heads than tails", "the number of heads is greater than the number of tails"}:
        return Event("coin_balance", (">",))
    if text in {"more tails than heads", "the number of tails is greater than the number of heads"}:
        return Event("coin_balance", ("<",))
    return None


def probability_clause(text):
    match = re.fullmatch(r"(?:what is|what's|find|determine|compute) (?:the )?probability (?:that |of )?(.+)", text)
    return match[1] if match else None


def statements(text):
    lhs, sep, rhs = text.partition(". ")
    if sep and parse_law(lhs):
        yield parse_law(lhs), probability_clause(rhs)
    match = re.fullmatch(r"(?:if|when) ([^,]+), (.+)", text)
    if match and parse_law(match[1]):
        yield parse_law(match[1]), probability_clause(match[2])
    full_event = probability_clause(text)
    if not full_event:
        return
    for sep in (" when ", " if ", " with ", " in ", " on "):
        event, delim, law_text = full_event.rpartition(sep)
        if delim and parse_law(law_text):
            yield parse_law(law_text), event
    match = re.fullmatch(r"randomly (?:drawing|picking|selecting|choosing) (.+) from (.+)", full_event)
    if match and deck(match[2]) and parse_card_predicate(match[1]) is not None:
        yield Law("card", 1), match[1]
    match = re.fullmatch(r"(?:a|one) randomly (?:drawn|selected|chosen) card from (.+?) (?:is|will be) (.+)", full_event)
    if match and deck(match[1]):
        yield Law("card", 1), match[2]


def compile_question(question):
    if not isinstance(question, str) or not 1 <= len(question) <= 850:
        return None
    text = plain(question)
    form = None
    suffix = re.search(r"[?.] (?:express|give|write|state) (?:(?:your|the) )?(?:answer|result|probability) as (?:an? )?([^?]+?)[.]?$", text)
    if suffix:
        form = suffix[1]
        if form not in FORMS:
            return None
        text = text[:suffix.start() + 1]
    if not text.endswith(("?", ".")):
        return None
    candidates = set()
    for law, event_text in statements(text[:-1]):
        if not event_text:
            continue
        if law.kind == "card":
            event = parse_card_event(event_text)
        elif law.kind == "dice":
            event = parse_dice_event(event_text, law.count)
        else:
            event = parse_coin_event(event_text, law.count)
        if event:
            candidates.add(Compiled(law, event, form))
    return next(iter(candidates)) if len(candidates) == 1 else None


def verified_model(question, fallback):
    candidate = compile_question(question)
    return candidate.model() if candidate is not None else fallback()

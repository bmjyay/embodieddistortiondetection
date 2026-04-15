"""Stage 3: Linguistic feature extraction via spaCy and regex lexicons.

Produces a Features dataclass that is passed both to the Claude classifier
and stored in the SQLite event log.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import spacy

_nlp: spacy.language.Language | None = None


def _get_nlp() -> spacy.language.Language:
    global _nlp
    if _nlp is None:
        print("[feature_extractor] Loading spaCy en_core_web_sm…")
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


# ── Lexicons ──────────────────────────────────────────────────────────────────

ABSOLUTIST_TERMS: frozenset[str] = frozenset({
    "always", "never", "everyone", "no one", "nobody", "everybody",
    "everything", "nothing", "all", "none", "every", "forever",
    "completely", "totally", "absolutely", "certainly", "definitely",
    "impossible", "must", "should", "have to", "need to",
})

CATASTROPHISING_TERMS: frozenset[str] = frozenset({
    "terrible", "horrible", "awful", "disaster", "catastrophe", "ruined",
    "destroyed", "devastated", "unbearable", "worst", "end of the world",
    "can't cope", "can't handle",
})

MIND_READING_PATTERNS: list[str] = [
    r"they think",
    r"he thinks",
    r"she thinks",
    r"they (?:must |probably )?(?:hate|dislike|resent|look down on)",
    r"everyone (?:must |probably )?(?:hate|think|believe)",
    r"i know (?:they|he|she|everyone)",
    r"i can tell (?:they|he|she)",
]

FORTUNE_TELLING_PATTERNS: list[str] = [
    r"(?:it|this|that) (?:will|is going to) (?:go wrong|fail|be a disaster|be terrible)",
    r"i(?:'m| am) going to (?:fail|mess up|lose|be rejected)",
    r"nothing (?:will|is going to) work",
    r"i(?:'ll| will) never",
    r"i (?:know|bet) (?:it|this|that) (?:will|won't)",
]

EMOTIONAL_REASONING_PATTERNS: list[str] = [
    r"i feel (?:like|that) (?:i am|i'm|it means)",
    r"because i feel .+ (?:it must|it has to|it is) (?:be )?true",
    r"i feel (?:worthless|stupid|like a failure|like a loser)",
]

LABELLING_TERMS: frozenset[str] = frozenset({
    "loser", "failure", "idiot", "stupid", "worthless", "incompetent",
    "useless", "pathetic", "hopeless", "moron",
})

_FIRST_PERSON = frozenset({"i", "me", "my", "myself", "mine"})


# ── Feature dataclass ─────────────────────────────────────────────────────────

@dataclass
class Features:
    text: str

    absolutist_count: int = 0
    absolutist_terms: list[str] = field(default_factory=list)

    catastrophising_count: int = 0
    catastrophising_terms: list[str] = field(default_factory=list)

    mind_reading: bool = False
    fortune_telling: bool = False
    emotional_reasoning: bool = False

    self_labelling: bool = False
    labelling_terms: list[str] = field(default_factory=list)

    negation_present: bool = False
    personal_pronoun_ratio: float = 0.0

    sentence_count: int = 0
    word_count: int = 0

    def to_dict(self) -> dict:
        return {
            "absolutist_count": self.absolutist_count,
            "absolutist_terms": self.absolutist_terms,
            "catastrophising_count": self.catastrophising_count,
            "catastrophising_terms": self.catastrophising_terms,
            "mind_reading": self.mind_reading,
            "fortune_telling": self.fortune_telling,
            "emotional_reasoning": self.emotional_reasoning,
            "self_labelling": self.self_labelling,
            "labelling_terms": self.labelling_terms,
            "negation_present": self.negation_present,
            "personal_pronoun_ratio": round(self.personal_pronoun_ratio, 3),
            "sentence_count": self.sentence_count,
            "word_count": self.word_count,
        }


# ── Public API ────────────────────────────────────────────────────────────────

def extract_features(text: str) -> Features:
    """Return a populated Features object for the given utterance."""
    nlp = _get_nlp()
    doc = nlp(text)
    lower = text.lower()

    f = Features(text=text)
    f.sentence_count = len(list(doc.sents))

    tokens = [t for t in doc if not t.is_space]
    f.word_count = len(tokens)

    # Absolutist terms (word-boundary aware)
    for term in ABSOLUTIST_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", lower):
            f.absolutist_count += 1
            f.absolutist_terms.append(term)

    # Catastrophising terms
    for term in CATASTROPHISING_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", lower):
            f.catastrophising_count += 1
            f.catastrophising_terms.append(term)

    # Mind reading
    f.mind_reading = any(re.search(p, lower) for p in MIND_READING_PATTERNS)

    # Fortune telling
    f.fortune_telling = any(re.search(p, lower) for p in FORTUNE_TELLING_PATTERNS)

    # Emotional reasoning
    f.emotional_reasoning = any(
        re.search(p, lower) for p in EMOTIONAL_REASONING_PATTERNS
    )

    # Self-labelling
    found = [t for t in LABELLING_TERMS if re.search(r"\b" + re.escape(t) + r"\b", lower)]
    f.self_labelling = bool(found)
    f.labelling_terms = found

    # Negation (spaCy dependency label)
    f.negation_present = any(t.dep_ == "neg" for t in doc)

    # First-person pronoun density
    if tokens:
        fp_count = sum(1 for t in tokens if t.text.lower() in _FIRST_PERSON)
        f.personal_pronoun_ratio = fp_count / len(tokens)

    print(f"[feature_extractor] {f.to_dict()}")
    return f

"""Turn a free-text question into a structured query with simple rules.

Rules find years, intent words and exact names; rapidfuzz catches typos in
country names and metric words ("vacination", "Japn"). Nothing here uses
a language model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .data import METRICS

INTENTS = ("value", "highest", "lowest", "compare", "trend")

# Metrics where a higher number is worse, so "best" means "lowest".
LOWER_IS_BETTER = {"Infant_Mortality", "Disease_Rate"}

HIGHEST_WORDS = (
    "highest", "most", "top", "max", "maximum", "largest", "greatest", "biggest",
    "longest", "richest", "leading", "leads", "lead", "higher",
)
LOWEST_WORDS = (
    "lowest", "least", "minimum", "min", "smallest", "fewest", "bottom",
    "poorest", "shortest", "lower",
)
TREND_WORDS = (
    "trend", "trends", "over time", "change", "changed", "changing", "increase",
    "increased", "increasing", "decrease", "decreased", "decreasing", "grow", "grew",
    "growth", "improve", "improved", "improving", "decline", "declined", "declining",
    "slope", "evolve", "evolved", "rise", "rose", "rising", "fall", "fell", "falling",
)
COMPARE_WORDS = ("compare", "compared", "comparison", "versus", "vs", "vs.", "difference")
LATEST_WORDS = ("latest", "most recent", "recent", "last year", "newest", "current", "now")

COUNTRY_ALIASES = {
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "britain": "United Kingdom",
    "great britain": "United Kingdom",
    "england": "United Kingdom",
    "usa": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "united states of america": "United States",
    "america": "United States",
}

STOPWORDS = {
    "what", "which", "where", "when", "with", "that", "this", "than", "then", "from",
    "have", "does", "were", "was", "the", "and", "for", "had", "has", "how", "did",
    "country", "countries", "year", "years", "rate", "between", "show", "tell", "about",
    "give", "data", "average", "mean", "value", "values", "their", "there", "over",
    "time", "since", "until", "before", "after", "during", "best", "worst",
}

YEAR_RE = re.compile(r"\b(19[5-9]\d|20\d{2})\b")
WORD_RE = re.compile(r"[a-z][a-z.']*")


@dataclass
class ParsedQuestion:
    text: str
    countries: list[str] = field(default_factory=list)
    regions: list[str] = field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    latest: bool = False
    metric: str | None = None
    intent: str | None = None
    fuzzy_matches: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """Plain summary of what the parser understood."""
        parts = []
        parts.append("countries: " + (", ".join(self.countries) if self.countries else "none"))
        if self.regions:
            parts.append("regions: " + ", ".join(self.regions))
        if self.year_from is not None and self.year_from == self.year_to:
            parts.append(f"year: {self.year_from}")
        elif self.year_from is not None or self.year_to is not None:
            lo = self.year_from if self.year_from is not None else "start"
            hi = self.year_to if self.year_to is not None else "end"
            parts.append(f"years: {lo} to {hi}")
        elif self.latest:
            parts.append("year: latest")
        else:
            parts.append("year: none")
        parts.append("metric: " + (METRICS[self.metric].label if self.metric else "none"))
        parts.append("intent: " + (self.intent or "none"))
        if self.fuzzy_matches:
            parts.append("fuzzy matches: " + ", ".join(self.fuzzy_matches))
        return "; ".join(parts)


def _has_phrase(text: str, phrase: str) -> bool:
    return re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", text) is not None


def _blank(text: str, phrase: str) -> str:
    pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
    return re.sub(pattern, lambda m: " " * len(m.group(0)), text)


def _ngrams(words: list[str], n: int) -> list[str]:
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


def _find_places(
    text: str, original: str, countries: list[str], regions: list[str]
) -> tuple[list[str], list[str], list[str], str]:
    """Exact names first (longest first, so 'South Africa' beats 'Africa'),
    then aliases, then fuzzy matching for typos. Matched text is blanked so a
    word is used once."""
    found_c: list[str] = []
    found_r: list[str] = []
    fuzzy: list[str] = []
    names = [(c, "c") for c in countries] + [(r, "r") for r in regions]
    names.sort(key=lambda x: len(x[0]), reverse=True)
    positions: dict[str, int] = {}
    for name, kind in names:
        low = name.lower()
        m = re.search(r"(?<![a-z])" + re.escape(low) + r"(?![a-z])", text)
        if m:
            positions[name] = m.start()
            (found_c if kind == "c" else found_r).append(name)
            text = _blank(text, low)

    country_set = set(countries)
    for alias in sorted(COUNTRY_ALIASES, key=len, reverse=True):
        target = COUNTRY_ALIASES[alias]
        if target in country_set and target not in found_c:
            m = re.search(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", text)
            if m:
                positions[target] = m.start()
                found_c.append(target)
                text = _blank(text, alias)
    # "US" only when written in capitals, so "tell us" is not a country.
    if "United States" in country_set and "United States" not in found_c:
        m = re.search(r"\bUS\b", original)
        if m:
            positions["United States"] = m.start()
            found_c.append("United States")

    words = [w.strip(".'") for w in WORD_RE.findall(text)]
    words = [w[:-2] if w.endswith("'s") else w for w in words]
    for name, kind in names:
        if name in found_c or name in found_r:
            continue
        n = len(name.split())
        best = 0.0
        best_gram = ""
        for gram in _ngrams(words, n):
            if len(gram) < 4 or gram in STOPWORDS:
                continue
            score = fuzz.ratio(gram, name.lower())
            if score > best:
                best, best_gram = score, gram
        if best >= 85:
            positions[name] = text.find(best_gram)
            (found_c if kind == "c" else found_r).append(name)
            fuzzy.append(f"'{best_gram}' -> {name}")
            text = _blank(text, best_gram)

    found_c.sort(key=lambda c: positions.get(c, 0))
    found_r.sort(key=lambda r: positions.get(r, 0))
    return found_c, found_r, fuzzy, text


def _find_metric(text: str) -> tuple[str | None, str | None]:
    aliases = [(a, col) for col, m in METRICS.items() for a in m.aliases]
    aliases.sort(key=lambda x: len(x[0]), reverse=True)
    for alias, col in aliases:
        if _has_phrase(text, alias):
            return col, None
    words = [w.strip(".'") for w in WORD_RE.findall(text)]
    best = (0.0, None, "")
    for alias, col in aliases:
        n = len(alias.split())
        for gram in _ngrams(words, n):
            if len(gram) < 5 or gram in STOPWORDS:
                continue
            score = fuzz.ratio(gram, alias)
            if score > best[0]:
                best = (score, col, gram)
    if best[0] >= 85:
        return best[1], f"'{best[2]}' -> {METRICS[best[1]].label}"
    return None, None


def _find_years(text: str) -> tuple[int | None, int | None]:
    years = [int(y) for y in YEAR_RE.findall(text)]
    if not years:
        return None, None
    if len(years) >= 2:
        return min(years), max(years)
    year = years[0]
    if re.search(r"\b(since|after|from)\s+" + str(year), text):
        return year, None
    if re.search(r"\b(until|till|before|up to|through)\s+" + str(year), text):
        return None, year
    return year, year


def parse_question(question: str, countries: list[str], regions: list[str]) -> ParsedQuestion:
    original = " ".join(question.split())
    text = original.lower()
    parsed = ParsedQuestion(text=original)

    parsed.year_from, parsed.year_to = _find_years(text)
    work = YEAR_RE.sub(lambda m: " " * len(m.group(0)), text)

    for phrase in LATEST_WORDS:
        if _has_phrase(work, phrase):
            parsed.latest = True
            work = _blank(work, phrase)

    parsed.countries, parsed.regions, fuzzy, work = _find_places(
        work, original, countries, regions
    )
    parsed.fuzzy_matches.extend(fuzzy)

    parsed.metric, metric_fuzzy = _find_metric(work)
    if metric_fuzzy:
        parsed.fuzzy_matches.append(metric_fuzzy)

    has = lambda words: any(_has_phrase(work, w) for w in words)  # noqa: E731
    highest = has(HIGHEST_WORDS)
    lowest = has(LOWEST_WORDS)
    best = _has_phrase(work, "best")
    worst = _has_phrase(work, "worst")
    if best or worst:
        bad_metric = parsed.metric in LOWER_IS_BETTER
        if best:
            highest, lowest = (False, True) if bad_metric else (True, False)
        else:
            highest, lowest = (True, False) if bad_metric else (False, True)
    trend = has(TREND_WORDS)
    compare = has(COMPARE_WORDS)

    if trend and parsed.countries:
        parsed.intent = "trend"
    elif highest and not lowest:
        parsed.intent = "highest"
    elif lowest and not highest:
        parsed.intent = "lowest"
    elif highest and lowest:
        # e.g. "highest and lowest": take the first word used.
        first_hi = min(work.find(w) for w in HIGHEST_WORDS + ("best",) if _has_phrase(work, w))
        first_lo = min(work.find(w) for w in LOWEST_WORDS + ("worst",) if _has_phrase(work, w))
        parsed.intent = "highest" if first_hi < first_lo else "lowest"
    elif compare or len(parsed.countries) >= 2:
        parsed.intent = "compare" if len(parsed.countries) >= 2 else None
    elif parsed.countries:
        parsed.intent = "value"
    return parsed

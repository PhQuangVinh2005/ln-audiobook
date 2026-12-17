"""Validated Hepburn → Vietnamese, exclusively for speech before chunking."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import re
import unicodedata

import yaml

from lnab.speech_g2p import TOKEN as NATIVE_TOKEN, compact, installed
from lnab.storage import atomic_write, data_hash

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "config/pronunciation/romaji_vi.yaml"
# Romaji with optional Hepburn macrons, and Unicode boundaries: never match
# the ASCII fragments of Vietnamese words.
LATIN = "A-Za-zĀĪŪĒŌāīūēō"
TOKENS = re.compile(rf"(?<!\w)[{LATIN}]+(?:[-'][{LATIN}]+)*(?!\w)")
MORAE = {}
for _onset, _vowels in {
    "": "aiueo", "k": "aiueo", "g": "aiueo", "s": "aueo", "sh": "i",
    "t": "aeo", "ts": "u", "ch": "i", "n": "aiueo", "h": "aieo", "f": "u",
    "m": "aiueo", "r": "aiueo", "b": "aiueo", "p": "aiueo", "d": "aeo",
    "z": "aueo", "j": "aiuo", "y": "auo", "w": "ao",
    "ky": "auo", "gy": "auo", "ny": "auo", "hy": "auo", "my": "auo",
    "ry": "auo", "by": "auo", "py": "auo", "shy": "", "chy": "",
}.items():
    for _vowel in _vowels:
        MORAE[_onset + _vowel] = (_onset, _vowel)
for _onset in ("sh", "ch"):
    for _vowel in "auo":
        MORAE[_onset + _vowel] = (_onset, _vowel)
ORDERED_MORAE = sorted(MORAE, key=len, reverse=True)
MACRONS = str.maketrans({"ā": "aa", "ī": "ii", "ū": "uu", "ē": "ee", "ō": "ou"})


def load_rules(path=None):
    return yaml.safe_load(Path(path or DEFAULT_RULES_PATH).read_text(encoding="utf-8"))


def parse_romaji(token):
    """Full conservative Hepburn parse; n, macrons, long vowels and gemination."""
    word = unicodedata.normalize("NFC", token.casefold()).translate(MACRONS)
    if not re.fullmatch(r"[a-z]+(?:'[a-z]+)*", word):
        return None
    result, index = [], 0
    while index < len(word):
        # Sokuon is not legal at the end or before a random consonant.
        geminate = (index + 1 < len(word) and word[index] == word[index + 1]
                    and word[index] in "kstpb")
        tch = word.startswith("tch", index)
        if geminate or tch:
            index += 1
            if not any(word.startswith(m, index) for m in ORDERED_MORAE):
                return None
        if word[index] == "n" and (index + 1 == len(word) or word[index + 1] not in "aiueoy"):
            if not result or result[-1] == "n":
                return None
            result.append("n")
            index += 1
            if index < len(word) and word[index] == "'":
                index += 1
            continue
        mora = next((m for m in ORDERED_MORAE if word.startswith(m, index)), None)
        if mora is None:
            return None
        result.append(mora)
        index += len(mora)
    return result or None


def _options(mora, rules):
    onset, vowel = MORAE[mora]
    primary = rules.get("mora_overrides", {}).get(mora)
    if primary is None:
        primary = [rules["onsets"][onset][vowel] + rules["vowels"][vowel]]
    options = []
    for spelling in primary:
        options.extend([spelling, *rules.get("alternatives", {}).get(spelling, [])])
    return list(dict.fromkeys(options))


def _assemble_candidates(morae, rules):
    units, index = [], 0
    while index < len(morae):
        mora = morae[index]
        if mora == "n":
            if not units:
                return []
            finals = [option + "n" for option in units[-1]]
            units[-1] = [value for option in finals for value in (
                option, *rules.get("alternatives", {}).get(option, []))]
            index += 1
            continue
        onset, vowel = MORAE[mora]
        # Collapse any number of repeated long-vowel morae, not adjacent glides.
        while index + 1 < len(morae) and morae[index + 1] in "aiueo":
            following = morae[index + 1]
            target = rules.get("long_vowels", {}).get(vowel + following)
            if not target:
                break
            vowel = target
            index += 1
        spelled_mora = onset + vowel
        if spelled_mora not in MORAE:
            return []
        units.append(_options(spelled_mora, rules))
        index += 1
    # Bound the generic table's Cartesian alternatives; deterministic order.
    from itertools import islice
    return ["-".join(parts) for parts in islice(product(*units), 128)]


def validate_respelling(respelling, rules=None, pipeline=None):
    return (pipeline or installed()).validate(respelling)


def respell_romaji(morae, rules, pipeline=None):
    tried, failures = [], []
    for candidate in _assemble_candidates(morae, rules):
        tried.append(candidate)
        ok, detail = validate_respelling(candidate, rules, pipeline)
        if ok:
            return candidate, {"status": "validated", "reason": "validated",
                               "phonemes": detail["phonemes"], "alternatives_tried": tried}
        failures.append(detail["reason"])
    return None, {"status": "fallback", "reason": "no_valid_alternative",
                  "alternatives_tried": tried, "validation_failures": failures}


@lru_cache(maxsize=4096)
def english_frequency(word):
    from wordfreq import zipf_frequency
    return zipf_frequency(word.casefold(), "en")


def normalize_caps_terms(text, rules=None):
    """Normalize uppercase runs with glued digits/extensions; preserve acronyms."""
    rules = rules or load_rules()
    acronyms = set(rules["acronyms"])
    pattern = re.compile(r"(?<!\w)[A-Z][A-Z0-9]*(?:\.[A-Z]+)*(?: +[A-Z][A-Z0-9]*(?:\.[A-Z]+)*)*(?!\w)")
    def render(match):
        run = match.group()
        if not re.search(r"[A-Z]\d|\.[A-Z]", run):
            return run
        def word(token):
            parts = re.fullmatch(r"([A-Z]+)(\d*)((?:\.[A-Z]+)*)", token)
            base, digits, extensions = parts.groups()
            value = base if base in acronyms or len(base) <= 2 else base.title()
            return value + (" " + digits if digits else "") + "".join(
                " chấm " + ext.lower() for ext in extensions.split(".") if ext)
        return " ".join(word(token) for token in run.split())
    return pattern.sub(render, text)


class Pronunciation:
    """Private lexicons: overrides win, but never bypass native validation."""
    def __init__(self, names=(), series_dir=None, rules_path=None, pipeline=None):
        self.rules = load_rules(rules_path)
        self.names = {piece.casefold() for name in names for piece in name.split()}
        self.series_dir = Path(series_dir) if series_dir else None
        self.engine = pipeline or installed()
        self.auto_path = self.series_dir / "pronunciation.auto.yaml" if self.series_dir else None
        self.override_path = self.series_dir / "pronunciation.override.yaml" if self.series_dir else None
        self.auto = self._load(self.auto_path)
        self.override = self._load(self.override_path)
        self.stats = {"rejected": [], "context_fallbacks": []}
        self.identity = {"algorithm_version": 1, "rules": self.rules, "g2p": self.engine.identity,
                         "overrides": self.override, "names": sorted(self.names)}

    @staticmethod
    def _load(path):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) if path and path.is_file() else {}
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError("Pronunciation lexicon must be a source → spelling/record mapping")
        return data

    def _save(self):
        if self.auto_path:
            if not any(parent.name == "work" for parent in self.auto_path.resolve().parents):
                raise ValueError("Generated pronunciation lexicon must stay under ignored work/")
            self.auto_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(self.auto_path, yaml.safe_dump(self.auto, allow_unicode=True, sort_keys=True))

    def candidates(self, text):
        try:
            routes = self.engine.audit(text)["tokens"]
        except ValueError as exc:
            self.stats["rejected"].append({"reason": str(exc)})
            return []
        known = self.names
        suffixes = self.rules["honorifics"]
        found = []
        spans = list(TOKENS.finditer(text))
        for index, match in enumerate(spans):
            token = match.group()
            pieces = token.rsplit("-", 1)
            base, suffix = (pieces[0], pieces[1].lower()) if (
                len(pieces) == 2 and pieces[1].lower() in suffixes) else (token, None)
            attested = base.casefold() in known
            if not attested and (not base[0].isupper() or base.isupper()):
                continue
            morae = parse_romaji(base)
            if not morae:
                continue
            frequency = english_frequency(base)
            if not attested and frequency >= self.rules["common_english_zipf_threshold"]:
                continue
            # The native normalizer folds Hepburn macrons before routing.
            normalized_base = self.engine.pipeline.normalizer.normalize(base).casefold()
            actual_routes = [t["route"] for t in routes if t["word"].casefold() == normalized_base]
            if not any(route in {"en", "en-oov"} for route in actual_routes):
                continue
            end = match.end()
            if suffix is None and index + 1 < len(spans):
                nxt = spans[index + 1]
                if nxt.group().lower() in suffixes and not text[end:nxt.start()].strip():
                    suffix, end = nxt.group().lower(), nxt.end()
            found.append({"source": base, "suffix": suffix, "start": match.start(), "end": end,
                          "morae": morae, "known_name": attested, "english_zipf": frequency})
        return found

    def _resolve(self, item):
        source = item["source"]
        key = next((k for k in self.override if k.casefold() == source.casefold()), None)
        if key is not None:
            row = self.override[key]
            spelling = row if isinstance(row, str) else row.get("respelling")
            if spelling is None or spelling == source:
                return source
            ok, detail = self.engine.validate(spelling)
            if not ok:
                self.stats["rejected"].append({"source": source, "override": True, **detail})
                return source
            return spelling
        fingerprint = data_hash(self.identity)
        row = self.auto.get(source, {})
        if not isinstance(row, dict) or row.get("identity") != fingerprint:
            spelling, detail = respell_romaji(item["morae"], self.rules, self.engine)
            if spelling:
                spelling = spelling[0].upper() + spelling[1:] if source[0].isupper() else spelling
            row = {"respelling": spelling or source, **detail, "identity": fingerprint,
                   "evidence": {k: item[k] for k in ("known_name", "english_zipf")}}
            self.auto[source] = row
        # Cached lexicons are data, not trust: validate again before use.
        spelling = row["respelling"]
        if spelling != source and not self.engine.validate(spelling)[0]:
            return source
        return spelling

    def resolve_lexicon(self, texts):
        effective = {}
        for text in texts:
            for item in self.candidates(normalize_caps_terms(text, self.rules)):
                effective[item["source"]] = self._resolve(item)
        self._save()
        return effective

    def apply(self, text):
        text = normalize_caps_terms(text, self.rules)
        for item in reversed(self.candidates(text)):
            spelling = self._resolve(item)
            if spelling == item["source"]:
                continue
            if item["suffix"]:
                choices = self.rules["honorifics"][item["suffix"]]
                spelling = next((spelling + "-" + suffix for suffix in choices
                                 if self.engine.validate(spelling + "-" + suffix)[0]), None)
                if spelling is None:
                    self.stats["rejected"].append({"source": item["source"], "reason": "honorific_invalid"})
                    continue
            proposed = text[:item["start"]] + spelling + text[item["end"]:]
            # Inspect the native output in the real surrounding text too. This
            # catches ambiguous syllables pulled into English by adjacent terms.
            try:
                tokens = [t for t in self.engine.audit(proposed)["tokens"] if t["route"] != "punct"]
            except ValueError as exc:
                self.stats["context_fallbacks"].append({"source": item["source"], "reason": str(exc)})
                continue
            syllables = re.split(r"[-\s]+", spelling.casefold())
            # Locate THIS occurrence by its normalized prefix, not a substring
            # search that might find another, correctly pronounced occurrence.
            prefix = self.engine.pipeline.normalizer.normalize(proposed[:item["start"]])
            prefix = re.sub(r"</?en>", "", prefix, flags=re.I)
            preceding = [m.group().casefold() for m in NATIVE_TOKEN.finditer(prefix)
                         if re.fullmatch(r"\w+(?:['’]\w+)*", m.group())]
            start = len(preceding)
            run = tokens[start:start + len(syllables)]
            valid = ([t["word"].casefold() for t in tokens[:start]] == preceding
                     and [t["word"].casefold() for t in run] == syllables and all(
                         t["phonemes"] == compact(self.engine.readings(t["word"])["vi"]) for t in run))
            if valid:
                text = proposed
            else:
                self.stats["context_fallbacks"].append({"source": item["source"], "reason": "context_route"})
        self._save()
        return text


def e1_names_from_candidates(candidates, *, threshold=2.5):
    # E1 aliases may contain entire evidence sentences. Never attest every word
    # of such a sentence as a name. Require a complete, capitalized name-shaped
    # value (<=4 Hepburn components), with at least one uncommon component.
    values = []
    for key in ("characters", "places", "locations"):
        for card in (candidates or {}).get(key, []):
            if card.get("label"):
                values.append(card["label"])
            for fact in card.get("facts", []):
                if fact.get("field") in {"name", "alias", "mention"} and isinstance(fact.get("value"), str):
                    if fact.get("status") != "rejected":
                        values.append(fact["value"])
    shaped = [value.split() for value in values if re.fullmatch(
        r"[A-ZĀĪŪĒŌ][a-zāīūēō]+(?: [A-ZĀĪŪĒŌ][a-zāīūēō]+){0,3}", value)
        and all(parse_romaji(w) for w in value.split())]
    names = {word for parts in shaped if any(english_frequency(w) < threshold for w in parts) for word in parts}
    # Common-English-frequency short forms need actual E1 evidence AND a rare
    # full-name prefix, not a blanket exemption for ordinary English terms.
    names.update(word for parts in shaped for word in parts if len(word) >= 3
                 and any(root.casefold().startswith(word.casefold()) and root != word
                         for root in tuple(names)))
    return names


def for_context(ctx):
    """Read saved E1 only. No translation call, state writes or glossary loading."""
    names = set()
    if ctx.state.job("v2-merge", "e1_merge"):
        from lnab.translation.literary import saved
        names = e1_names_from_candidates(saved(ctx, "e1_merge", "v2-merge").get("candidates"),
                                        threshold=load_rules()["common_english_zipf_threshold"])
    work = ctx.paths.root.parents[1]
    series = work / ctx.series_id if ctx.series_id else None
    return Pronunciation(names=names, series_dir=series)

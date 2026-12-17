"""Read-only sea-g2p 0.9.1 dictionary evidence and exact output alignment.

The Rust API exposes no Vietnamese route audit. Read its installed SEAP v1/v2
tables, then align *actual* pipeline output to dictionary readings. No IPA
alphabet heuristic, forced-English comparison, or copied upstream dictionary.
Unknown formats/versions or unalignable output fail closed.
"""
from functools import lru_cache
import hashlib
from importlib.metadata import version
import mmap
from pathlib import Path
import re
import struct

TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)


def compact(text):
    return re.sub(r"\s+", "", text.replace("<en>", "")).strip()


class SeaG2P:
    def __init__(self):
        import sea_g2p
        self.version = version("sea-g2p")
        if self.version != "0.9.1":
            raise ValueError("Pronunciation audit requires verified sea-g2p==0.9.1")
        self.pipeline = sea_g2p.SEAPipeline(lang="vi")
        path = Path(sea_g2p.__file__).parent / "sea_g2p.bin"
        with path.open("rb") as file:
            self.data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        data = self.data
        if len(data) < 32 or data[:4] != b"SEAP":
            raise ValueError("Unsupported sea-g2p dictionary")
        fmt, self.strings, self.merged, self.common, self.offsets, self.mp, self.cp = (
            struct.unpack_from("<7I", data, 4))
        if fmt not in {1, 2}:
            raise ValueError("Unsupported SEAP dictionary version")
        self.base = 48 if fmt == 2 else 32
        for pos, count, size in ((self.offsets, self.strings, 4),
                                 (self.mp, self.merged, 8), (self.cp, self.common, 12)):
            if pos < self.base or pos + count * size > len(data):
                raise ValueError("Invalid SEAP table bounds")
        self.identity = {"sea_g2p": self.version, "dictionary_sha256": hashlib.sha256(data).hexdigest()}

    def _string(self, index):
        if index >= self.strings:
            raise ValueError("Invalid SEAP string index")
        start = self.base + struct.unpack_from("<I", self.data, self.offsets + index * 4)[0]
        end = self.data.find(b"\0", start)
        if not self.base <= start <= end < len(self.data):
            raise ValueError("Invalid SEAP string offset")
        return self.data[start:end].decode("utf-8")

    def _lookup(self, word, pos, count, size):
        lo, hi = 0, count
        while lo < hi:
            mid = (lo + hi) // 2
            ids = struct.unpack_from("<" + "I" * size, self.data, pos + mid * size * 4)
            key = self._string(ids[0])
            if key < word:
                lo = mid + 1
            elif key > word:
                hi = mid
            else:
                return tuple(self._string(index) for index in ids[1:])
        return None

    @lru_cache(maxsize=8192)
    def readings(self, word):
        word = word.casefold()
        merged = self._lookup(word, self.mp, self.merged, 2)
        if merged is not None:
            phone = merged[0]
            return {"en" if "<en>" in phone else "vi": phone.replace("<en>", "").strip()}
        common = self._lookup(word, self.cp, self.common, 3)
        if common is not None:
            return {lang: phone.replace("<en>", "").strip()
                    for lang, phone in zip(("vi", "en"), common) if phone}
        return {}

    def audit(self, text):
        """Align native output against all dictionary readings, not a route emulation."""
        normalized = self.pipeline.normalizer.normalize(text)
        # Tags are directives, not spoken tokens. Their actual reading is still
        # determined by the native output below (including the special English a).
        normalized = re.sub(r"</?en>", "", normalized, flags=re.I)
        matches = list(TOKEN.finditer(normalized))
        actual = self.pipeline.run(text)
        target = compact(actual)
        choices = []
        for match in matches:
            word = match.group()
            if re.fullmatch(r"\w+(?:['’]\w+)*", word):
                entries = self.readings(word)
                options = [(compact(phone), lang) for lang, phone in entries.items()]
                if word.casefold() == "a" and "en" in entries:
                    options.append(("ɐ", "en"))
                if not options:
                    phone = compact(self.pipeline.g2p.convert(word))
                    route = "en-oov" if word.isascii() else "unknown"
                    options = [(phone, route)]
            else:
                phone = word if word in ",.!?" else "," if word in ";:" else "." if word == "…" else ""
                options = [(phone, "punct")]
            choices.append(options)

        # Iterative matching also supports long pre-chunking segments without
        # Python recursion-depth dependence. Offsets merge equivalent paths.
        states = {0: ()}
        for options in choices:
            following = {}
            for offset, prefix in states.items():
                for phone, route in options:
                    if target.startswith(phone, offset):
                        following.setdefault(offset + len(phone), prefix + ((route, phone),))
            states = following
            if not states:
                break
        alignment = states.get(len(target))
        if alignment is None:
            raise ValueError("sea-g2p output cannot be aligned to installed dictionary; retain source")
        return {"normalized": normalized, "phonemes": actual, "tokens": [
            {"word": match.group(), "start": match.start(), "end": match.end(),
             "route": route, "phonemes": phone}
            for match, (route, phone) in zip(matches, alignment)]}

    def validate(self, respelling):
        syllables = re.split(r"[-\s]+", respelling.casefold())
        if not syllables or any(not s or not s.isalpha() for s in syllables):
            return False, {"reason": "invalid_syllable_syntax"}
        # Some dictionary entries (notably bare "gi" → z) are fragments, not
        # syllables. Vietnamese syllable readings in this dictionary carry a
        # stress/nucleus marker. Refuse consonant-only dictionary fragments.
        missing = [s for s in syllables if "ˈ" not in self.readings(s).get("vi", "")]
        if missing:
            return False, {"reason": "no_vietnamese_dictionary_reading", "invalid_syllables": missing}
        try:
            audit = self.audit(respelling)
        except ValueError as exc:
            return False, {"reason": str(exc)}
        spoken = [t for t in audit["tokens"] if t["route"] != "punct"]
        ok = ([t["word"].casefold() for t in spoken] == syllables
              and all(t["phonemes"] == compact(self.readings(t["word"])["vi"]) for t in spoken))
        return ok, {"reason": "validated" if ok else "not_vietnamese_in_context", **audit}


@lru_cache(maxsize=1)
def installed():
    return SeaG2P()

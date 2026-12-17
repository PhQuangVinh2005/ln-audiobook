"""Audition-only masked CER and word-timestamp pause proxies (not ground truth).

Names are bounded wildcard spans in a minimum-edit word alignment. All other
hypothesis words, including insertions, remain in CER. The chosen masks and
anchor confidence are returned for inspection; no ASR text is 'corrected'.
"""
from functools import lru_cache
import re
import statistics


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def cer(reference, hypothesis):
    """Punctuation-free, casefolded CER, including normalized word spaces."""
    def normalize(text):
        return " ".join(words(text))
    a, b = normalize(reference), normalize(hypothesis)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j-1] + 1, previous[j-1] + (ca != cb)))
        previous = current
    return previous[-1]/max(1, len(a)), a, b


def _units(text, names):
    if not names:
        return [(word, None) for word in words(text)]
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
                         + r")(?!\w)", re.I)
    result, offset = [], 0
    for match in pattern.finditer(text):
        result.extend((word, None) for word in words(text[offset:match.start()]))
        source = match.group().casefold()
        spelling = names.get(source, source)
        result.append((source, max(1, len(words(spelling)))))
        offset = match.end()
    result.extend((word, None) for word in words(text[offset:]))
    return result


def masked_metrics(reference, timestamp_words, names):
    """names maps casefolded ORIGINAL tokens to their expected respelling."""
    units = _units(reference, names)
    hyp = [dict(item, token=word) for item in timestamp_words for word in words(item["word"])]
    n, m = len(units), len(hyp)

    @lru_cache(maxsize=None)
    def align(i, j):
        if i == n:
            return float(m - j), tuple(("insert", None, k, k + 1) for k in range(j, m))
        token, name_length = units[i]
        options = []
        if name_length is not None:
            # Bound masks; do not let a name consume the next exact lexical
            # anchor when one exists within the search window.
            limit = min(m - j, 2 * name_length + 2)
            if i + 1 < n and units[i + 1][1] is None:
                next_word = units[i + 1][0]
                anchor = next((k for k in range(j + 1, j + limit)
                               if hyp[k]["token"] == next_word), None)
                if anchor is not None:
                    limit = min(limit, anchor - j)
            for length in range(limit + 1):
                score, tail = align(i + 1, j + length)
                options.append((score + (.6 if length == 0 else .1 + .001 * length),
                                (("name", i, j, j + length),) + tail))
        else:
            if j < m:
                score, tail = align(i + 1, j + 1)
                options.append((score + (token != hyp[j]["token"]),
                                (("word", i, j, j + 1),) + tail))
            score, tail = align(i + 1, j)
            options.append((score + 1, (("delete", i, j, j),) + tail))
        if j < m:
            score, tail = align(i, j + 1)
            options.append((score + 1, (("insert", None, j, j + 1),) + tail))
        return min(options, key=lambda option: option[0])

    _, alignment = align(0, 0)
    masked, spans = set(), []
    exact = {i for kind, i, start, end in alignment if kind == "word"
             and end > start and units[i][0] == hyp[start]["token"]}
    for kind, index, start, end in alignment:
        if kind != "name":
            continue
        masked.update(range(start, end))
        anchors = (index - 1 in exact) or (index + 1 in exact)
        spans.append({"name": units[index][0], "hyp_start": start, "hyp_end": end,
                      "anchored": anchors, "asr_words": [h["token"] for h in hyp[start:end]],
                      "pause_before_s": max(0, hyp[start]["start"] - hyp[start - 1]["end"])
                      if anchors and start > 0 and end > start else None,
                      "max_internal_s": max([max(0, hyp[k]["start"] - hyp[k-1]["end"])
                                             for k in range(start + 1, end)], default=0)
                      if end > start else None})
    kept_ref = " ".join(token for token, name in units if name is None)
    kept_hyp = " ".join(item["token"] for index, item in enumerate(hyp) if index not in masked)
    rate, normalized_ref, normalized_hyp = cer(kept_ref, kept_hyp)
    return {"masked_cer": rate, "masked_reference": normalized_ref, "masked_hypothesis": normalized_hyp,
            "name_spans": spans, "unanchored_names": sum(not s["anchored"] for s in spans),
            "max_internal_pause_s": max([max(0, hyp[k]["start"] - hyp[k-1]["end"])
                                          for k in range(1, m)], default=0),
            "asr_words": len(hyp)}


def distribution(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"n": 0, "mean": None, "p90": None}
    position = (len(values) - 1) * .9
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return {"n": len(values), "mean": statistics.mean(values),
            "p90": values[low] + (values[high] - values[low]) * (position - low)}

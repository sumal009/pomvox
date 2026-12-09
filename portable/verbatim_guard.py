"""Verbatim guard for coaching transcripts.

The cleanup model may only REMOVE words (fillers, stutters, a superseded
clause) and change punctuation and capitals. It may never ADD a word, change
a word, or quietly drop a meaningful one. Anything else falls back to the
raw transcript, which is always kept as the record.

check(raw, cleaned) -> (ok, report)
  inserted: words in the output that are not in the raw, in order
            (an invented or changed word, e.g. "so" in "I hope so",
            "there" for "their")
  dropped:  content words removed from the raw that are not fillers,
            stutter repeats, or inside a self-correction
"""
import re

FILLERS = {
    "um", "uh", "er", "ah", "hmm", "mm", "like", "you", "know", "so", "yeah",
    "okay", "ok", "basically", "actually", "just", "well", "i", "mean",
    "wait", "no", "nah", "scratch", "that", "hold", "on", "kind", "of", "sort",
    "honestly", "right",
}
# Joining words that punctuation can replace ("..., and then" -> ". Then").
JOINERS = {"and", "then"}
LIST_CUES = {"let's", "make", "a", "list", "here's", "of", "to", "do", "dos", "todo", "todos",
             "we", "have", "bullet", "points"}
COUNTERS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "first", "second", "third", "number"}
CORRECTION = re.compile(
    r"\b(?:wait|no\s*,?\s*no|i mean|scratch that|actually|make that|or rather|hold on)\b",
    re.IGNORECASE,
)


def words(s: str) -> list[str]:
    s = s.lower().replace("’", "'")
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s)


def check(raw: str, cleaned: str, max_dropped: int = 0):
    r, c = words(raw), words(cleaned)
    # Inserted: walk the output; each word must match the next unused raw word.
    inserted, j, kept = [], 0, []
    for w in c:
        k = j
        while k < len(r) and r[k] != w:
            k += 1
        if k == len(r):
            inserted.append(w)
        else:
            kept.append(k)
            j = k + 1
    kept_set = set(kept)
    has_correction = bool(CORRECTION.search(raw))
    content = [w for w in r if w not in FILLERS]
    list_made = bool(re.search(r"^\s*(?:- |\d+\. )", cleaned, re.M))
    dropped_at = []
    for i, w in enumerate(r):
        if i in kept_set or w in FILLERS or w in JOINERS:
            continue
        ahead = [x for x in r[i + 1:i + 9] if x not in FILLERS]
        near = ahead + [x for x in r[max(0, i - 8):i] if x not in FILLERS]
        # Restart or stutter: the speaker says the word again close by
        # ("the budget is, um, the budget is"; "the uh the api"). The model
        # may keep either copy, so look both ways.
        if w in near:
            continue
        # False start cut mid-word: "def ... definitely".
        if any(x.startswith(w) and x != w for x in ahead):
            continue
        # A list the speaker asked for replaces its spoken cue and counters.
        if list_made and (w in LIST_CUES or w in COUNTERS):
            continue
        dropped_at.append((i, w))
    del content
    # A self-correction legitimately removes the superseded words, which come
    # just BEFORE the correction marker ("the CMO role wait no the COO role").
    # Only those are excused; a word dropped after the correction, or far
    # before it, still fails ("... by March I hope" losing "hope").
    # "wait" counts only as "wait no" / "wait wait": "push it today or maybe
    # wait" uses it as a verb, and must not excuse dropping "maybe".
    marker_pos = [i for i, w in enumerate(r) if w in ("mean", "scratch", "actually", "rather")]
    marker_pos += [i for i in range(len(r) - 1) if r[i] == "wait" and r[i + 1] in ("no", "wait")]
    marker_pos += [i for i in range(len(r) - 1) if r[i] == "no" and r[i + 1] == "wait"]
    marker_pos += [i for i in range(len(r) - 1) if r[i] == "no" and r[i + 1] == "no"]
    marker_pos += [i for i, w in enumerate(r) if w == "no" and i > 0 and r[i - 1] == "wait"]

    def superseded(i: int) -> bool:
        return any(0 < m - i <= 8 for m in marker_pos)

    fail_dropped = [w for i, w in dropped_at if not superseded(i)]
    dropped = [w for _, w in dropped_at]
    ok = not inserted and len(fail_dropped) <= max_dropped
    return ok, {"inserted": inserted, "dropped": dropped, "correction": has_correction}


if __name__ == "__main__":
    import json
    import sys
    for path in sys.argv[1:]:
        data = json.load(open(path))
        passed = 0
        print(f"== {path}")
        for name, row in data.items():
            ok, rep = check(row["raw"], row["out"])
            passed += ok
            if not ok:
                print(f"  BLOCK {name}: inserted={rep['inserted']} dropped={rep['dropped']}")
        print(f"  verbatim-safe: {passed}/{len(data)} (the rest fall back to the raw transcript)")

"""
Edit planning for the web demo.

1. plan_with_llm(): a small instruct LLM (Qwen2.5-7B-Instruct, Apache-2.0) reads the numbered,
   disfluent transcript and writes the same kind of edit plan complete_speech.py takes.
2. sanitize(): checks the plan against the transcript, so a bad LLM answer can never crash the
   renderer or add a long invented passage. Sure fillers ("uh", "um") are always cut.
3. plan_from_text(): the "Correct" button. The user's corrected text (typed or dictated) is diffed
   word by word against the ORIGINAL transcript, which gives a delete/replace/insert plan directly.

No state: everything comes in as arguments and goes out as return values.
"""
from __future__ import annotations

import difflib
import json
import re

FILLERS_SURE = {"um", "umm", "uh", "uhh", "uhm", "er", "erm", "ah", "eh", "hmm", "mm", "mhm"}
MAX_NEW_WORDS_PER_ITEM = 8
MAX_NEW_WORDS_TOTAL = 16


def norm(t: str) -> str:
    return re.sub(r"[^a-z0-9']", "", t.lower())


SYSTEM = """You edit transcripts of short spoken clips so they become complete, sensible speech in the speaker's own words.
You get the transcript as numbered words: [i]word. You answer with ONE JSON object and nothing else:
{"delete": [[from, to], ...], "replace": [{"from": i, "to": j, "text": "new words"}], "insert": [{"before": i, "text": "new words"}]}
Ranges are inclusive word numbers. Rules:
- Prefer cutting: fillers (um, uh, and the speaker's own habits like "you know", "like", "okay" used as filler), repeated words, false starts, restarts, abandoned fragments, and self-corrections (keep only the corrected version).
- Every cut word is real audio of the speaker, so cutting is always safe. Added words are synthesized, so add as FEW words as possible, only to finish a sentence or join two pieces grammatically.
- Never add facts, opinions or topics the speaker did not say. If the meaning of a fragment is unclear, delete it rather than guess.
- When the speaker corrects themselves later in the clip, apply the correction where the mistake was and delete the correction aside.
- If several small additions sit close together, use one "replace" over that whole phrase instead.
- Keep the speaker's wording and order everywhere else. If the speech is already clean, return empty lists."""

EXAMPLE_IN = ("[0]Okay, [1]so [2]there [3]is [4]a [5]topic. [6]Classrooms [7]should [8]not [9]be [10]allowed [11]to [12]have "
              "[13]pets. [14]So, [15]in [16]favor [17]of [18]this, [19]uh, [20]if [21]you [22]have [23]pets, [24]then [25]it's "
              "[26]going [27]to [28]make [29]the [30]classroom [31]a [32]mess. [33]Un [34]tidy, [35]they [36]are [37]going [38]to "
              "[39]make [40]sounds [41]so [42]difficult [43]for [44]students [45]to [46]study. [47]And, [48]uh, [49]I [50]think "
              "[51]what [52]I [53]told [54]was, [55]uh, [56]not [57]in [58]favor. [59]Okay, [60]confusing. [61]No, [62]the "
              "[63]point [64]against [65]it, [66]sorry.")
EXAMPLE_OUT = json.dumps({"delete": [[0, 0], [19, 19], [47, 66]],
                          "replace": [{"from": 15, "to": 18, "text": "against having pets,"}],
                          "insert": [{"before": 42, "text": "it's"}]})


def numbered(words: list[dict]) -> str:
    return " ".join(f"[{i}]{w['raw']}" for i, w in enumerate(words))


def build_messages(words: list[dict]) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": EXAMPLE_IN},
            {"role": "assistant", "content": EXAMPLE_OUT},
            {"role": "user", "content": numbered(words)}]


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def sanitize(plan: dict, words: list[dict]) -> dict:
    """Clamp indices, drop overlaps and over-long additions, always cut sure fillers."""
    n = len(words)
    used = [False] * n
    out = {"delete": [], "replace": [], "insert": []}
    new_total = 0

    def ok_range(a, b):
        return isinstance(a, int) and isinstance(b, int) and 0 <= a <= b < n and not any(used[a:b + 1])

    def ok_text(t):
        nonlocal new_total
        if not isinstance(t, str) or not t.strip():
            return False
        k = len(t.split())
        if k > MAX_NEW_WORDS_PER_ITEM or new_total + k > MAX_NEW_WORDS_TOTAL:
            return False
        new_total += k
        return True

    for r in plan.get("replace", []) or []:
        try:
            a, b, t = int(r["from"]), int(r["to"]), r["text"]
        except (KeyError, TypeError, ValueError):
            continue
        if ok_range(a, b) and ok_text(t):
            out["replace"].append({"from": a, "to": b, "text": t.strip()})
            for i in range(a, b + 1):
                used[i] = True
    for d in plan.get("delete", []) or []:
        try:
            a, b = int(d[0]), int(d[1])
        except (IndexError, TypeError, ValueError):
            continue
        a, b = max(0, a), min(n - 1, b)
        # a delete may overlap an existing one; just mark the free words
        free = [i for i in range(a, b + 1) if not used[i]]
        for i in free:
            used[i] = True
    for i, w in enumerate(words):  # sure fillers always go
        if norm(w["raw"]) in FILLERS_SURE:
            used[i] = True
    repl_words = {i for r in out["replace"] for i in range(r["from"], r["to"] + 1)}
    dels = [i for i in range(n) if used[i] and i not in repl_words]
    out["delete"] = _runs(dels)
    if len(dels) + len(repl_words) >= n:  # never cut everything
        return {"delete": [], "replace": [], "insert": []}
    slots = set()
    for ins in plan.get("insert", []) or []:
        try:
            s, t = int(ins["before"]), ins["text"]
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= s <= n and s not in slots and s not in {r["from"] for r in out["replace"]} and ok_text(t):
            out["insert"].append({"before": s, "text": t.strip()})
            slots.add(s)
    return out


def _runs(idx: list[int]) -> list[list[int]]:
    runs = []
    for i in sorted(idx):
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return runs


def plan_from_text(words: list[dict], corrected: str) -> dict:
    """Diff the user's wanted text against the original transcript (word level, punctuation ignored)."""
    orig = [norm(w["raw"]) for w in words]
    raw_new = corrected.split()
    new = [norm(t) for t in raw_new]
    keep = [i for i, t in enumerate(new) if t]
    raw_new = [raw_new[i] for i in keep]
    new = [new[i] for i in keep]
    sm = difflib.SequenceMatcher(a=orig, b=new, autojunk=False)
    plan = {"delete": [], "replace": [], "insert": []}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "delete":
            plan["delete"].append([i1, i2 - 1])
        elif op == "replace":
            plan["replace"].append({"from": i1, "to": i2 - 1, "text": " ".join(raw_new[j1:j2])})
        elif op == "insert":
            plan["insert"].append({"before": i1, "text": " ".join(raw_new[j1:j2])})
    return plan


def final_words(words: list[dict], plan: dict) -> list[dict]:
    """The text the plan produces, as [{"text", "added"}] pieces (for highlighting)."""
    n = len(words)
    action = ["keep"] * n
    for a, b in plan.get("delete", []):
        for i in range(a, b + 1):
            action[i] = "del"
    new_at: dict[int, list[str]] = {}
    for r in plan.get("replace", []):
        for i in range(r["from"], r["to"] + 1):
            action[i] = "del"
        new_at.setdefault(r["from"], []).append(r["text"])
    for ins in plan.get("insert", []):
        new_at.setdefault(ins["before"], []).append(ins["text"])
    out = []
    for i in range(n + 1):
        for t in new_at.get(i, []):
            out.append({"text": t, "added": True})
        if i < n and action[i] == "keep":
            out.append({"text": words[i]["raw"], "added": False})
    return out


def describe(words: list[dict], plan: dict) -> list[str]:
    """Plain-language list of changes, for the Changes download."""
    lines = []
    for a, b in plan.get("delete", []):
        lines.append(f"Removed: \"{' '.join(w['raw'] for w in words[a:b + 1])}\"")
    for r in plan.get("replace", []):
        lines.append(f"Replaced \"{' '.join(w['raw'] for w in words[r['from']:r['to'] + 1])}\" with \"{r['text']}\" (new words in your cloned voice)")
    for ins in plan.get("insert", []):
        where = f"before \"{words[ins['before']]['raw']}\"" if ins["before"] < len(words) else "at the end"
        lines.append(f"Added \"{ins['text']}\" {where} (in your cloned voice)")
    return lines or ["No changes: the speech was already clean."]


# ---------------------------------------------------------------------------------------------
# Text-first planning (used by the demo): the LLM writes the cleaned transcript, and the plan is
# derived by diffing it against the original words. Models are much better at writing a clean
# sentence than at picking word numbers, and the diff can never cut in the middle of a phrase
# the model kept.
# ---------------------------------------------------------------------------------------------
SYSTEM_TEXT = """You clean up the transcript of a short spoken clip so it reads as complete, sensible speech, using the speaker's OWN words.
Rules:
1. Remove fillers (um, uh, and the speaker's filler habits like "you know", "like", "okay", "so" when used as filler), repeated words, false starts, abandoned fragments, and self-corrections (keep only the corrected version).
2. Keep every other word exactly as spoken, in the same order. Do not paraphrase, do not reorder, do not fix grammar that is already understandable.
3. You may ADD at most a few short words (never more than 6 in one place) only where a sentence would otherwise be broken. Never add facts, names, opinions or topics the speaker did not say.
4. If a fragment's meaning is unclear, delete the whole fragment rather than guess. Never delete single words from the middle of a sentence you keep.
5. Every sentence you output must be complete and grammatical on its own.
Answer with the cleaned transcript only, nothing else."""

EXAMPLES_TEXT = [
    ("Okay, so there is a topic. Classrooms should not be allowed to have pets. So, in favor of this, uh, if you have pets, "
     "then it's going to make the classroom a mess. Un tidy, they are going to make sounds so difficult for students to study. "
     "And, uh, I think what I told was, uh, not in favor. Okay, confusing. No, the point against it, sorry.",
     "so there is a topic. Classrooms should not be allowed to have pets. So, against having pets, if you have pets, then "
     "it's going to make the classroom a mess. Un tidy, they are going to make sounds so it's difficult for students to study."),
    ("Um, so yesterday I, I went to the, the market and, you know, I was, I wanted to buy, like, some fruit but the, uh, "
     "they were closed. And then, um, the the bus was late so I, I just went home.",
     "Yesterday I went to the market and I wanted to buy some fruit but they were closed. And then the bus was late so I just went home."),
]


def build_text_messages(words: list[dict]) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_TEXT}]
    for a, b in EXAMPLES_TEXT:
        msgs += [{"role": "user", "content": a}, {"role": "assistant", "content": b}]
    msgs.append({"role": "user", "content": " ".join(w["raw"] for w in words)})
    return msgs


def check_plan(words: list[dict], plan: dict) -> str | None:
    """Reason to reject a plan, or None if it is acceptable."""
    n = len(words)
    new = [len(x["text"].split()) for x in plan.get("replace", []) + plan.get("insert", [])]
    if any(k > MAX_NEW_WORDS_PER_ITEM for k in new):
        return "too many new words in one place"
    if sum(new) > MAX_NEW_WORDS_TOTAL:
        return "too many new words overall"
    cut = sum(b - a + 1 for a, b in plan.get("delete", [])) + sum(r["to"] - r["from"] + 1 for r in plan.get("replace", []))
    if cut > 0.7 * n:
        return "would cut most of the recording"
    # A cut that starts after a word with no punctuation and ends on a word with no punctuation joins two
    # half-sentences. One or two can be a real restart; more is the signature of a garbled edit.
    soft = FILLERS_SURE | {"like", "so", "okay", "yeah", "and", "but", "i"}
    mid = 0
    for a, b in plan.get("delete", []):
        span = words[a:b + 1]
        if all(norm(w["raw"]) in soft for w in span):
            continue
        if all(i > 0 and norm(words[i]["raw"]) == norm(words[i - 1]["raw"]) for i in range(a, b + 1)):
            continue
        before_open = a > 0 and not re.search(r"[.,!?;:]$", words[a - 1]["raw"])
        end_open = not re.search(r"[.,!?;:]$", words[b]["raw"])
        if before_open and end_open and b + 1 < n:
            mid += 1
    if mid > 2:
        return f"{mid} cuts inside sentences"
    return None


def filler_only_plan(words: list[dict]) -> dict:
    """Safe fallback: cut sure fillers and immediate word repeats only."""
    idx = [i for i, w in enumerate(words) if norm(w["raw"]) in FILLERS_SURE
           or (i > 0 and norm(w["raw"]) == norm(words[i - 1]["raw"]))]
    return {"delete": _runs(idx), "replace": [], "insert": []}

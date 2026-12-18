"""Frozen GSM8K scoring for the G4 exhaustive search."""
import json
import re
from pathlib import Path

from ayot_tasks import LIMIT, extract

ROOT = Path("output/g4_81")
PRIOR = Path("output/ayot")


ANSWER = re.compile(r"(?i)\b(?:(?:final\s+)?answer\s*:|final\s+answer(?=\s+(?:[+$\d-]|\\\$)))")


def parse(row, eos=(151645, 151643)):
    tokens = row["tokens"]
    if len(tokens) >= LIMIT["gsm8k"] and not set(eos).intersection(tokens):
        return None, "limit"
    final = extract("gsm8k", row["text"])[0].replace("**", "")
    if not final:
        return None, "no_final"
    fields = re.split(r"#{4,}", final)
    answers = set()
    for index, field in enumerate(fields[1:], 1):
        if index < len(fields)-1:
            # Markdown section headings are common in the reasoning.
            if re.match(r"(?i)\s*[a-z]", field) and not ANSWER.match(field.lstrip()):
                continue
            field = field.replace(r"\$", "$")
            field = re.sub(r"\$\$\s*\\boxed\{([\d,.]+)\}\s*\$\$", r"\1", field)
            field = re.split(r"(?i)\n\s*step-by-step explanation:", field)[0]
            field = re.sub(r"(?i)\n\s*#*\s*(?:final\s+)?answer:?\s*$", "", field)
        for part in ANSWER.split(field):
            if not part.strip():
                continue
            match = re.fullmatch(r"\s*([+-]?)\$?([+-]?[\d,]+(?:\.\d+)?)(?:%| +[a-zA-Z]+(?: per [a-zA-Z]+)?)?\.?\s*", part)
            if not match:
                return None, "extraction"
            value = extract("gsm8k", "#### " + match[1] + match[2])[1]
            if value is None:
                return None, "extraction"
            answers.add(value)
    if len(answers) > 1:
        return None, "conflict"
    return (answers.pop(), None) if answers else (None, "extraction")


def score(folder, previous=None, root=ROOT):
    rows = []
    changes = []
    for path in sorted(folder.glob("gsm8k-*.json")):
        for row in json.loads(path.read_text())["records"]:
            answer, reason = parse(row)
            correct = answer is not None and answer == row["gold"]
            result = dict(id=row["id"], answer=answer, correct=correct,
                          reason=reason or (None if correct else "wrong"))
            rows.append(result)
            if previous is not None:
                old = previous[len(rows)-1]
                if old["id"] != row["id"]:
                    raise ValueError(row["id"])
                if old["correct"] != correct:
                    changes.append(dict(before=old, after=result, cause=reason or "format"))
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != 659:
        raise ValueError(folder)
    out = root / folder.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(rows, indent=2))
    return dict(before=sum(r["correct"] for r in previous) if previous else None,
                after=sum(r["correct"] for r in rows), changes=changes)


if __name__ == "__main__":
    summary = {}
    for name in ("FP16", "A", "B", "C"):
        folder = PRIOR / name
        summary[name] = score(folder, json.loads((folder / "formatted_gsm8k.json").read_text()))
        print(name, summary[name])
    (ROOT / "rescore.json").write_text(json.dumps(summary, indent=2))

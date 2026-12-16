"""GSM8K secondary scoring. Preserve the frozen generation and strict scores."""
import re

from ayot_tasks import extract

RULE = ("Keep strict parses. In the final response only, accept a terminal #### "
        "numeric field across whitespace, allow repeated markers, optional **Answer:** and a "
        "trailing empty marker. Never search the reasoning for a number.")


def parse(text):
    final, answer, reason = extract("gsm8k", text)
    if reason == "extraction":
        match = re.search(r"(?m)^[ \t]*(?:####\s*)+(?:\*\*Answer:\*\*\s*)?(\$?[+-]?[\d,.]+)(?:\s+####)?\Z", final)
        if match:
            _, answer, reason = extract("gsm8k", "#### " + match[1])
    return answer, reason


def rescore(row):
    answer, reason = parse(row["text"])
    correct = answer == row["gold"] and answer is not None
    return dict(row, answer=answer, correct=correct,
                reason=reason if reason or correct else "wrong")


FORMAT_RULE = ("Secondary sensitivity analysis on previously unparsed, complete responses: "
               "last #### field only, ignore Markdown emphasis, an Answer label, trailing "
               "unit/percent or period. Repeated answers must agree. No unit conversion.")


def formatted(row):
    revised = rescore(row)
    if revised["reason"] != "extraction" or row["limit"]:
        return revised
    final = row["final"].replace("**", "").strip()
    fields = re.split(r"#{4,}", final)
    if len(fields) < 2:
        return revised
    tail = fields[-1].strip() or fields[-2].strip()
    answers = set()
    for part in re.split(r"(?i)\b(?:final\s+)?answer\s*:", tail):
        if not part.strip():
            continue
        match = re.fullmatch(r"\s*([+-]?\$?[\d,]+(?:\.\d+)?)(?:%| +[a-zA-Z]+(?: per [a-zA-Z]+)?)?\.?\s*", part)
        if not match:
            return revised
        value = extract("gsm8k", "#### " + match[1])[1]
        if value is None:
            return revised
        answers.add(value)
    if len(answers) != 1:
        return revised
    answer = answers.pop()
    correct = answer == row["gold"]
    return dict(row, answer=answer, correct=correct, reason=None if correct else "wrong")

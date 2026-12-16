"""Frozen development split and answer parsing for the G4 experiment."""
import hashlib
import re
from decimal import Decimal

LIMIT = {"mmlu": 16, "gsm8k": 768, "humaneval": 1024}
PROMPT = {
    "mmlu": "Choose the correct answer. Respond with only one letter (A, B, C, or D).\n\n{}",
    "gsm8k": "Solve step by step. End with a line containing #### followed by the numeric answer only.\n\n{}",
    "humaneval": "Implement the following Python function. Return the complete definition including any imports in one fenced Python code block. Do not include tests.\n\n{}",
}
RULES = {
    "mmlu": "Full match one uppercase A-D, optional trailing period",
    "gsm8k": "Last line #### numeric decimal, optional dollar sign and thousands commas",
    "humaneval": "One fenced python/py/untagged block, run check(entry_point) once",
}


def partition(task, rows):
    pairs = [(r["task_id"] if task == "humaneval" else f"{task}/test/{i}", r)
             for i, r in enumerate(rows)]
    pairs.sort(key=lambda p: hashlib.sha256(p[0].encode()).digest())
    half = len(pairs) // 2
    return pairs[:half], pairs[half:]


def question(task, row):
    if task == "humaneval":
        return row["prompt"]
    body = row["question"]
    if task == "mmlu":
        body += "".join(f"\n{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"]))
    return body


def extract(task, text):
    if "<think>" in text and "</think>" not in text.split("<think>")[-1]:
        return "", None, "no_final"
    final = text.rsplit("</think>", 1)[-1].strip()
    if not final:
        return "", None, "no_final"
    answer = None
    if task == "gsm8k":
        match = re.fullmatch(r"####\s*\$?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
                             final.splitlines()[-1])
        if match:
            answer = str(Decimal(match[1].replace(",", "")).normalize())
    elif task == "mmlu":
        if re.fullmatch(r"[A-D]\.?", final):
            answer = final[0]
    else:
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", final, re.S | re.I)
        if len(blocks) == 1 and blocks[0].strip():
            answer = blocks[0]
    return final, answer, None if answer is not None else "extraction"

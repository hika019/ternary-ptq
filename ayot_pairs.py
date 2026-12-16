"""Token-exact pairing of unmodified references and teacher answers."""
import re
import unicodedata
from collections import defaultdict

BUDGET = 65536


def normalized(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.findall(r"[a-z]+|[一-龥ぁ-んァ-ン]|\d+", re.sub(r"\d+", "0", text)))


class Overlap:
    """Filter exact, similar and embedded evaluation prompts."""
    def __init__(self, texts):
        self.exact = set()
        self.index = defaultdict(list)
        self.lengths = []
        for text in texts:
            self.exact.add(normalized(text))
            grams = self.grams(text)
            for gram in grams:
                self.index[gram].append(len(self.lengths))
            self.lengths.append(len(grams))

    @staticmethod
    def grams(text):
        words = normalized(text).split()
        return set(zip(words, words[1:], words[2:]))

    def matches(self, text):
        if normalized(text) in self.exact:
            return True
        grams = self.grams(text)
        counts = defaultdict(int)
        for gram in grams:
            for idx in self.index.get(gram, ()):
                counts[idx] += 1
                if counts[idx] >= max(3, .60 * min(len(grams), self.lengths[idx])):
                    return True
        return False


def choose(pairs, budget=BUDGET):
    # Exact subset sum on B, preserving the candidate order. For equal sums,
    # prefer early candidates. Keep all code and at least 16 explanation tokens.
    reachable = 1
    history = []
    mask = (1 << (budget + 1)) - 1
    for i, pair in enumerate(pairs):
        history.append(reachable)
        reachable |= (reachable << len(pair["B"])) & mask
        if reachable >> budget:
            selected = []
            remaining = budget
            for j in range(i, -1, -1):
                if not (history[j] >> remaining) & 1:
                    selected.append(pairs[j])
                    remaining -= len(pairs[j]["B"])
            selected.reverse()
            if remaining:
                raise ValueError("subset sum")
            excess = sum(len(p["C"]) for p in selected) - budget
            capacity = sum(p["capacity"] for p in selected)
            if 0 <= excess <= capacity:
                return selected, excess
            return None
    return None


def trim(selected, excess):
    capacity = sum(p["capacity"] for p in selected)
    if not 0 <= excess <= capacity:
        raise ValueError("insufficient explanation")
    for pair in selected:
        room = pair["capacity"]
        n = round(room * excess / capacity) if capacity else 0
        end = pair["end"]
        yield pair["C"][:end-n] + pair["C"][end:], n
        capacity -= room
        excess -= n

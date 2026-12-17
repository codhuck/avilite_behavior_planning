"""Small character language models for a separate intent benchmark.

They can suggest a clarification. Only the checked grammar can start a trip.
"""

import math
from collections import Counter

from .passenger import Command, parse

EXAMPLES = {
    "park": (
        "поставь машину на стоянку",
        "нужно припарковаться",
        "найди место для парковки",
        "паркуемся",
        "оставь автомобиль возле дома",
    ),
    "drop": (
        "высади меня у входа",
        "подвези к зданию",
        "оставь меня у дверей",
        "мне нужно выйти",
        "довези меня до входа",
    ),
    "why": ("почему стоим", "в чем причина", "объясни остановку", "какие есть варианты"),
    "wait": ("подожди немного", "давай подождем", "ждем здесь", "нужно ждать"),
    "stop": ("остановись сразу", "тормози", "стой", "прерви маневр"),
}


def tokens(text):
    s = "  " + text.lower().replace("ё", "е").strip(" !.?") + " "
    return [s[i : i + 3] for i in range(len(s) - 2)]


class IntentModel:
    """One smoothed trigram distribution per intent. No actuation authority."""

    def __init__(self, examples=EXAMPLES):
        self.counts = {
            key: Counter(t for s in group for t in tokens(s)) for key, group in examples.items()
        }
        self.vocab = len(set().union(*self.counts.values())) + 1

    def predict(self, text):
        grams = tokens(text)
        scores = {}
        for label, c in self.counts.items():
            scores[label] = sum(
                math.log((c[g] + 0.1) / (sum(c.values()) + 0.1 * self.vocab)) for g in grams
            )
        best, second = sorted(scores, key=scores.get, reverse=True)[:2]
        if scores[best] - scores[second] < 1.5 or sum(g in self.counts[best] for g in grams) < 3:
            return "unknown"
        return best

    def suggest(self, text, *args, **kwargs):
        checked = parse(text, *args, **kwargs)
        if checked.kind != "ask":
            return checked
        prompt = {
            "drop": "Вас нужно высадить? Назовите вход.",
            "park": "Нужна парковка? Укажите место.",
            "why": "Уточните, какое решение объяснить.",
            "stop": "Вы хотите остановиться? Скажите «Стой».",
            "wait": "Вы хотите подождать?",
        }.get(self.predict(text))
        return Command("ask", text=prompt or checked.text)

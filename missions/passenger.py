"""Versioned passenger requests, grounded references and auditable dialogue."""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from enum import Enum


class Interaction(str, Enum):
    ASK = "ASK_CLARIFICATION"
    PRESERVE = "PRESERVE_OPTIONS"
    OFFER = "NEGOTIATE"
    ABORT = "ABORT_MANEUVER"
    RETURN = "ROLLBACK"
    PREPARE = "PREPARE_ALTERNATIVE"
    CREEP = "CREEP_FOR_VISIBILITY"
    HELP = "REQUEST_ASSISTANCE"
    EXPLAIN = "EXPLAIN_DECISION"
    DEFER = "DEFER_DECISION"


@dataclass(frozen=True)
class Trip:
    """Deadlines are absolute times on the simulation clock, in seconds."""

    entrance: str | None
    park: bool
    alternative_allowed: bool = False
    drop_by: float | None = None
    park_by: float | None = None
    bay: str | None = None
    parking_type: str | None = None
    version: int = 1
    on_silence: str = "original"

    def __post_init__(self):
        for value in (self.drop_by, self.park_by):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("Invalid deadline")
        if self.version < 1 or self.on_silence not in {"original", "hold"}:
            raise ValueError("Invalid mission revision or timeout action")
        if not self.park and (self.bay or self.parking_type or self.park_by is not None):
            raise ValueError("Parking terms without parking")
        if self.entrance is None and self.drop_by is not None:
            raise ValueError("Drop deadline without a stop")
        if not self.park and not self.entrance:
            raise ValueError("No destination")
        if self.parking_type not in (
            None,
            "parallel",
            "perpendicular_forward",
            "perpendicular_reverse",
        ):
            raise ValueError("Unknown parking type")

    def revise(self, **changes):
        return replace(self, version=self.version + 1, **changes)


@dataclass(frozen=True)
class Command:
    kind: str
    trip: Trip | None = None
    text: str = ""


def parse(text, entrances, bays, *, now=0, clock_minutes=540, current=None, colors=None):
    """Controlled Russian commands. Never infer a location from an unknown colour."""
    s = " ".join(text.lower().replace("ё", "е").split()).strip(" !.,?")

    def ask(question):
        return Command("ask", text=question)

    if s.startswith(("почему", "зачем", "какие", "что еще", "а почему")):
        return Command("why", text=s)
    if s in ("да", "согласен", "хорошо"):
        return Command("yes")
    if s in ("нет", "отказываюсь", "не согласен"):
        return Command("no")
    if s in ("жди", "подожди", "подождать", "ждать"):
        return Command("wait")
    if s in ("вернись в полосу, едем к прежнему входу", "отмени высадку, едем к прежнему входу"):
        return Command("rejoin")
    stop = bool(re.search(r"\b(стой|остановись|стоп)\b|не паркуйся", s))
    if not stop and re.search(
        r"\bне (высаживай|езжай|паркуй|надо|хочу|нужно|припарковывай|меняй|напротив)", s
    ):
        return ask("Уточните, что нужно сделать.")
    if "противополож" in s or "напротив" in s:
        if not current or not current.bay or current.bay not in bays:
            return Command("stop") if stop else ask("Относительно какого места?")
        side = bays[current.bay].side
        matches = [key for key, bay in bays.items() if bay.side == -side]
        if len(matches) != 1:
            return Command("stop") if stop else ask("Уточните место на другой стороне.")
        return Command("stop_change" if stop else "change", current.revise(bay=matches[0]))
    if stop:
        return Command("stop")
    drops = [key for key, aliases in entrances.items() if any(alias in s for alias in aliases)]
    if len(drops) > 1:
        return ask("Какой вход выбрать?")
    if current and drops and len(s.split()) <= 4 and "высад" not in s:
        return Command("select", text=drops[0])
    park = bool(re.search("припарку|парковк|запарку", s))
    drop = bool(re.search("высад|отвез|довез", s))
    if drop and not drops:
        return ask("У какого входа вас высадить?")
    if not drop and not park:
        return ask("Уточните цель поездки или место парковки.")
    bay_id = None
    if re.search(r"бел\w* (автомобил|машин)", s):
        if colors is None:
            return ask("Цвет неизвестен. Уточните место.")
        matches = [key for key in bays if colors.get(key) == "white"]
        if len(matches) != 1:
            return ask("Не удалось однозначно определить белую машину. Уточните место.")
        bay_id = matches[0]
    elif re.search(r"(красн|черн|син|сер|зелен)\w* (машин|автомобил)", s) or (
        re.search("рядом с|возле", s) and not drops
    ):
        return ask("Уточните ориентир.")
    times = list(re.finditer(r"(?:до|к)\s*(\d{1,2})(?::(\d\d)|\s*утра)\b", s))
    deadline = park_deadline = None
    for m in times:
        h, minute = int(m[1]), int(m[2] or 0)
        if h >= 24 or minute >= 60 or h * 60 + minute <= clock_minutes:
            return ask("Укажите будущее время в формате ЧЧ:ММ.")
        value = now + 60 * (h * 60 + minute - clock_minutes)
        if not drop or (park and "парку" in s[: m.start()]):
            if park_deadline is not None:
                return ask("Уточните срок парковки.")
            park_deadline = value
        elif deadline is None:
            deadline = value
        else:
            return ask("Уточните срок высадки.")
    if deadline is not None and park_deadline is not None and park_deadline <= deadline:
        return ask("Уточните сроки высадки и парковки.")
    if not times and re.search("опазд|опозд|успеть|до [0-9]|к [0-9]", s):
        return ask("К какому времени нужно успеть?")
    auto = bool(
        re.search("найди другое|у любого входа|любой вход|можно другой", s)
    ) and not re.search(r"спроси|согласуй|не (ищи|надо|можно|выбирай)", s)
    mode = next(
        (
            v
            for k, v in (
                ("параллел", "parallel"),
                ("задним", "perpendicular_reverse"),
                ("передним", "perpendicular_forward"),
            )
            if k in s
        ),
        None,
    )
    if not park and (mode or bay_id):
        return ask("Нужно ли парковаться после высадки?")
    return Command(
        "trip",
        Trip(
            drops[0] if drop else None,
            park,
            auto,
            deadline if drop else None,
            park_deadline,
            bay_id,
            mode,
        ),
    )


class Journal:
    """Append-only JSON journal. Every decision has an observation time and revision."""

    def __init__(self, map_id):
        self.map_id = map_id
        self.events = []

    def add(self, now, trip, action, reason, **facts):
        prev = self.events[-1]["hash"] if self.events else ""
        row = dict(
            index=len(self.events),
            time=round(float(now), 5),
            map=self.map_id,
            version=trip.version if trip else 0,
            action=str(getattr(action, "value", action)),
            reason=reason,
            facts=facts,
            previous=prev,
        )
        row = json.loads(json.dumps(row, allow_nan=False))
        row["hash"] = self.digest(row)
        self.events.append(row)
        return row

    @staticmethod
    def digest(row):
        data = json.dumps(row, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def replay(cls, events):
        last = ""
        trip = None
        for i, row in enumerate(events):
            fields = dict(row)
            signature = fields.pop("hash")
            if (
                signature != cls.digest(fields)
                or fields["previous"] != last
                or fields["index"] != i
                or (i and (row["time"] < events[i - 1]["time"] or row["map"] != events[0]["map"]))
            ):
                raise ValueError("Broken decision history")
            if row["action"] == "MISSION":
                trip = Trip(**row["facts"]["contract"])
            if row["version"] != (trip.version if trip else 0):
                raise ValueError("Wrong mission version")
            last = signature
        return trip

    def mission(self, now, trip):
        self.add(now, trip, "MISSION", "accepted", contract=asdict(trip))

    @staticmethod
    def evidence(rows, question):
        options = "вариант" in question or "еще" in question
        why_bypass = "объех" in question or "объезд" in question
        changed = "измен" in question or "помен" in question
        key = "options" if options else "bypass_reason" if why_bypass else "message"
        for e in reversed(rows):
            action, facts = e["action"], e["facts"]
            if action == Interaction.EXPLAIN:
                continue
            if changed:
                if (
                    action in ("WITHDRAW", "EXPIRED", "COMMIT", Interaction.ABORT)
                    and "message" in facts
                ):
                    return e, facts["message"]
                continue
            if options and action in (
                "COMMIT",
                "EXPIRED",
                "MISSION",
                "REQUEST_ASSISTANCE",
                "CANCELLED",
                "WAIT",
                "YIELD",
            ):
                break
            if why_bypass and action in (
                "COMMIT",
                "MISSION",
                "WAIT",
                "PARK",
                "PHASE",
                "REQUEST_ASSISTANCE",
                "RESUME",
            ):
                break
            if "останов" in question and action not in (
                "YIELD",
                "WAIT",
                "REQUEST_ASSISTANCE",
                "ABORT_MANEUVER",
                "DEFER_DECISION",
                "CANCELLED",
            ):
                continue
            if key in facts:
                if options:
                    return e, "; ".join(
                        f"{k} — прогноз {v:.1f} с" for k, v in facts[key].items()
                    ) or "Нет подтверждённых вариантов."
                return e, facts[key]
        return None, None

    def explain(self, now, trip, question, index=None):
        if index is not None and not 0 <= index < len(self.events):
            raise ValueError("Unknown decision")
        rows = self.events if index is None else self.events[: index + 1]
        source, answer = self.evidence(rows, question)
        if source:
            answer = f"На {source['time']:.1f} с: {answer}"
        return self.add(
            now,
            trip,
            Interaction.EXPLAIN,
            "evidence" if source else "unknown",
            source=source["index"] if source else None,
            as_of=index,
            answer=answer or "Недостаточно данных для ответа.",
            question=question,
        )

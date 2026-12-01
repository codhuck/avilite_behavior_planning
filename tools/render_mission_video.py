"""Render a narrated-by-captions replay of recorded AVLite mission telemetry."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import math
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite/__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    W, H, FPS = 1920, 1080, 24
    BG, PANEL, GRID = "#101923", "#192632", "#2a3b49"
    TEXT, MUTED = "#edf2f5", "#a8b8c6"
    GREEN, RED, BLUE, AMBER = "#51d2a0", "#ff8279", "#74baff", "#f0c06c"
    DURATIONS = (5, 24, 25, 27, 7)
    FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
    FONTS = {}

    def font(size, bold=False):
        key = (size, bold)
        if key not in FONTS:
            name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
            FONTS[key] = ImageFont.truetype(str(FONT_DIR / name), size)
        return FONTS[key]

    def text(draw, xy, value, size=28, fill=TEXT, bold=False):
        draw.text(xy, value, font=font(size, bold), fill=fill)

    def wrap(draw, xy, value, width, size=28, fill=TEXT, bold=False, gap=10):
        line, y = "", xy[1]
        for word in value.split():
            trial = f"{line} {word}".strip()
            if draw.textlength(trial, font=font(size, bold)) > width and line:
                text(draw, (xy[0], y), line, size, fill, bold)
                y += size + gap
                line = word
            else:
                line = trial
        text(draw, (xy[0], y), line, size, fill, bold)
        return y + size + gap

    class Track:
        def __init__(self, row, layout):
            self.row = row
            samples = {r["time"]: r for r in row["telemetry"]}
            self.times = np.array(sorted(samples))
            ordered = [samples[t] for t in self.times]
            positions = [layout.local((r["x"], r["y"])) for r in ordered]
            self.xy = np.array(positions) * [layout.stretch, layout.lateral]
            self.yaw = np.unwrap([r["yaw"] - layout.yaw for r in ordered])
            self.speed = np.array([r["speed"] for r in ordered])
            if not np.isfinite(np.r_[self.times, self.xy.ravel(), self.speed, self.yaw]).all():
                raise ValueError("Video source contains nonfinite telemetry")
            self.events = row.get("events", []) + [
                e for d in row.get("decisions", []) for e in d["result"]["events"]
            ]
            self.finish = float(self.times[-1])

        def position(self, now):
            return tuple(
                float(np.interp(now, self.times, a))
                for a in (self.xy[:, 0], self.xy[:, 1], self.yaw, self.speed)
            )

        def status(self, now, *, negotiating=False):
            if now >= self.finish - 0.01:
                return (
                    "МИССИЯ ВЫПОЛНЕНА"
                    if self.row["success"]
                    else (
                        "СРОК ИСТЁК"
                        if self.row.get("reason") == "deadline"
                        else "N УЖЕ НЕДОСТИЖИМА"
                    )
                )
            if negotiating and now < 45:
                return "Ожидание ответа пассажира"
            drops = [
                e
                for e in self.events
                if e["event"] == "service" and e["target"] in ("B", "C") and e["time"] <= now
            ]
            if drops:
                return "Высадка выполнена → парковка"
            decisions = self.row.get("decisions", [])
            if decisions and now < decisions[0]["time"] + decisions[0]["candidate"]["wait"]:
                return "Ожидание повторной проверки G"
            return "Движение к месту высадки"

    class Film:
        def __init__(self, report):
            self.report = report
            extension = json.loads((report / "extensions/report.json").read_text())
            credit = json.loads((report / "extensions/credit/report.json").read_text())
            manifest = json.loads((report / "correlated/manifests.json").read_text())
            raw_layout = next(
                e["layout"]
                for e in manifest["evaluation"]
                if e["layout"]["name"] == "test_hospital"
            )
            plugin = load_plugin()
            physics = importlib.import_module(plugin.__name__ + ".scenarios.mission_physics")
            self.layout = physics.ShuttleLayout(**raw_layout)
            case = next(
                c for c in credit["evaluation"] if c["map"] == "test_hospital" and c["park"] == "N"
            )
            rescue = next(
                a["result"]
                for a in case["alternatives"]
                if a["index"] == 0 and a["alternative"] == "B"
            )
            goals = [
                next(
                    r
                    for r in extension["goal_changes"]
                    if r["map"] == "test_hospital" and r["contract"]["parks"] == [p]
                )
                for p in ("N", "F")
            ]
            replies = [
                next(
                    r
                    for r in extension["negotiations"]
                    if r["map"] == "test_hospital" and r["delay"] == 35 and r["aware"] == aware
                )
                for aware in (True, False)
            ]
            self.tracks = {
                1: [Track(rescue, self.layout), Track(case["original"], self.layout)],
                2: [Track(r, self.layout) for r in goals],
                3: [Track(r, self.layout) for r in replies],
            }
            self.colors = {1: (GREEN, RED), 2: (BLUE, AMBER), 3: (GREEN, RED)}
            self.titles = {
                1: "Почему удачная высадка может сорвать поездку",
                2: "Конечная цель меняет первое решение",
                3: "Ответ пассажира тоже занимает время",
            }
            self.subtitles = {
                1: "Один исходный сбой. Сравниваем два продолжения: B → N и C → N.",
                2: "Одинаковая сцена и бюджет 100 секунд. Меняется только парковка.",
                3: "Подъезд G и парковка N закрыты. Ответ приходит через 35 секунд.",
            }
            self.x0, self.y0, self.scale = 190, 565, 7.8
            self.bases = {n: self.make_base(n) for n in (1, 2, 3)}

        def project(self, x, y):
            return self.x0 + x * self.scale, self.y0 - y * self.scale

        def base(self):
            im = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(im)
            text(d, (65, 28), "AVLite  /  MISSION RECOVERY", 23, GREEN, True)
            text(d, (1370, 28), "ЗАПИСАННЫЙ ПРОГОН · BasicSim", 22, MUTED)
            return im

        def make_base(self, scene):
            im = self.base()
            d = ImageDraw.Draw(im)
            text(
                d,
                (65, 88),
                f"0{scene} / " + ("РАННЕЕ РЕШЕНИЕ", "КОНЕЧНАЯ ЦЕЛЬ", "ПЕРЕСОГЛАСОВАНИЕ")[scene - 1],
                22,
                GREEN,
                True,
            )
            text(d, (65, 128), self.titles[scene], 42, bold=True)
            text(d, (65, 195), self.subtitles[scene], 27, MUTED)
            d.rounded_rectangle((60, 260, 1275, 815), 18, fill=PANEL)
            text(d, (86, 281), "Схема test_hospital · движение только вперёд →", 25, MUTED)
            for x in range(0, 141, 10):
                px, _ = self.project(x, 0)
                d.line((px, 365, px, 710), fill=GRID)
            for y in (-15, -10, -5, 0, 5, 10, 15):
                _, py = self.project(0, y)
                d.line((102, py, 1235, py), fill=GRID)
            for name in ("A", "B", "C", "N", "F", "G"):
                x, y = self.layout.sites[name]
                px, py = self.project(x * self.layout.stretch, y * self.layout.lateral)
                half_l, half_w = 3.2 * self.scale, 1.6 * self.scale
                d.rounded_rectangle(
                    (px - half_l, py - half_w, px + half_l, py + half_w),
                    4,
                    fill="#314555",
                    outline="#658093",
                    width=2,
                )
                text(d, (px - 10, py - 58 if y >= 0 else py + 22), name, 29, bold=True)
            px, _ = self.project(self.layout.approaches["N"][0] * self.layout.stretch, 0)
            for y in range(385, 713, 16):
                d.line((px, y, px, y + 7), fill="#8694a2", width=2)
            text(d, (px - 85, 720), "подъезд к N", 22, MUTED)
            text(
                d,
                (86, 777),
                "Цвета — отдельные прогоны; это не две машины в одной сцене.",
                21,
                MUTED,
            )
            d.rounded_rectangle((60, 849, 1860, 1005), 18, fill="#203140")
            return im

        def obstacle(self, draw, target):
            x, y = self.layout.sites[target]
            x, y = self.project(x * self.layout.stretch, y * self.layout.lateral)
            draw.rectangle((x - 22, y - 12, x + 22, y + 12), fill="#7d4646", outline=RED, width=2)
            draw.line((x - 13, y - 8, x + 13, y + 8), fill=RED, width=3)
            draw.line((x - 13, y + 8, x + 13, y - 8), fill=RED, width=3)

        def car(self, draw, track, now, color):
            x, y, yaw, _ = track.position(now)
            trail = track.xy[(track.times >= 9.1) & (track.times <= now)]
            points = [self.project(*p) for p in trail] + [self.project(x, y)]
            if len(points) > 1:
                draw.line(points, fill=color, width=5, joint="curve")
            c, s = math.cos(yaw), math.sin(yaw)
            body = [
                self.project(x + c * a - s * b, y + s * a + c * b)
                for a, b in ((-2.25, -1), (2.25, -1), (2.25, 1), (-2.25, 1))
            ]
            draw.polygon(body, fill=color, outline="#101923", width=2)
            front = [
                self.project(x + c * a - s * b, y + s * a + c * b)
                for a, b in ((1.2, 0), (-0.5, -0.6), (-0.5, 0.6))
            ]
            draw.polygon(front, fill="#101923")

        def sidebar(self, draw, scene, now):
            routes = {
                1: ("B → N", "C → N"),
                2: ("Цель N: ждать → B → N", "Цель F: сразу C → F"),
                3: ("Учесть задержку ответа", "Считать ответ мгновенным"),
            }
            labels = {
                1: ("РАННЯЯ АЛЬТЕРНАТИВА", "ИСХОДНОЕ РЕШЕНИЕ"),
                2: ("ПАРКОВКА N", "ПАРКОВКА F"),
                3: ("С ПЕРЕПРОВЕРКОЙ", "БАЗОВЫЙ ВАРИАНТ"),
            }
            for index, (track, color) in enumerate(zip(self.tracks[scene], self.colors[scene])):
                top = 260 + index * 230
                draw.rounded_rectangle((1300, top, 1860, top + 212), 16, fill=PANEL)
                draw.rectangle((1300, top + 18, 1305, top + 194), fill=color)
                text(draw, (1325, top + 18), labels[scene][index], 20, color, True)
                text(draw, (1325, top + 55), routes[scene][index], 28, TEXT, True)
                wrap(
                    draw,
                    (1325, top + 102),
                    track.status(now, negotiating=scene == 3),
                    500,
                    23,
                    color,
                    gap=5,
                )
                if scene == 3:
                    line = (
                        "C → F · новый бюджет 130 с"
                        if index == 0
                        else "C → F · прежний бюджет 100 с"
                    )
                else:
                    line = f"Скорость {max(0, track.position(now)[3]):.1f} м/с"
                text(draw, (1325, top + 167), line, 22, MUTED)
            text(draw, (1325, 737), f"Время симуляции: {now:05.1f} с", 26, TEXT)
            text(draw, (1325, 780), "Координаты из сохранённых логов", 20, MUTED)

        def chapter(self, scene, elapsed):
            duration = DURATIONS[scene]
            progress = min(1, max(0, (elapsed - 3) / (duration - 7)))
            start, end = 9.1, max(t.finish for t in self.tracks[scene])
            now = start + progress * (end - start)
            im = self.bases[scene].copy()
            d = ImageDraw.Draw(im)
            self.obstacle(d, "A")
            if scene == 2 and now < 25 or scene == 3:
                self.obstacle(d, "G")
            if scene == 3:
                self.obstacle(d, "N")
            for track, color in reversed(list(zip(self.tracks[scene], self.colors[scene]))):
                self.car(d, track, now, color)
            self.sidebar(d, scene, now)
            if scene == 1:
                caption = (
                    "Высадка — только часть задания. После неё ещё нужно успеть на парковку N."
                )
                if now >= self.tracks[1][1].finish:
                    caption = "У C высадка прошла успешно, но подъезд к N уже позади. Исправлять нужно было выбор места высадки."
                if progress == 1:
                    caption = (
                        "Повтор из того же состояния: выбор B позволяет выполнить обе части миссии."
                    )
            elif scene == 2:
                caption = "Для N планировщик ждёт открытия G и выбирает B. Для F сразу выбирает C."
                if progress == 1:
                    caption = "Обе миссии выполнены в срок. Будущая парковка изменила первое решение, а не только последний поворот."
            else:
                caption = "Автомобиль стоит, пока пассажир отвечает. Новое задание нельзя принять за него."
                if now >= 45:
                    caption = "После ответа: C → F и согласованное продление на 30 секунд. Выполнимость проверяется ещё раз."
                if now >= self.tracks[3][1].finish:
                    caption = "Без учёта 35 секунд ожидания срок истёк до парковки. С учётом задержки миссия завершена."
            wrap(d, (90, 884), caption, 1730, 33, gap=12)
            return im

        def card(self, closing):
            im = self.base()
            d = ImageDraw.Draw(im)
            if not closing:
                text(d, (85, 200), "План Б для всей поездки", 74, bold=True)
                text(d, (90, 315), "Высадить пассажира → припарковаться → успеть в срок", 35, MUTED)
                for i, (title, detail) in enumerate(
                    (
                        (
                            "01  Исправить раннее решение",
                            "Проиграть альтернативу из того же состояния",
                        ),
                        (
                            "02  Учитывать конечную цель",
                            "Разные парковки требуют разных первых задач",
                        ),
                        (
                            "03  Договориться о новом задании",
                            "Учесть время ответа и проверить выполнимость",
                        ),
                    )
                ):
                    y = 445 + i * 150
                    text(d, (90, y), title, 37, GREEN, True)
                    text(d, (90, y + 62), detail, 29, MUTED)
                text(
                    d,
                    (90, 955),
                    "Записанные прогоны AVLite / BasicSim. Это визуализация телеметрии, не запись CARLA.",
                    25,
                    MUTED,
                )
            else:
                text(d, (85, 180), "Механизмы работают. Гипотезу ещё проверяем.", 55, bold=True)
                for x, value, label in (
                    (90, "454", "прошедших теста"),
                    (690, "480", "контрольных поездок"),
                    (1290, "6/6 vs 3/6", "миссий в тесте задержки ответа"),
                ):
                    text(d, (x, 350), value, 66, GREEN, True)
                    wrap(d, (x, 450), label, 500, 28, MUTED)
                wrap(
                    d,
                    (90, 620),
                    "Обученный выбор продолжения пока не превзошёл сильный базовый метод, который знает общие подъезды.",
                    1690,
                    39,
                    gap=15,
                )
                wrap(
                    d,
                    (90, 815),
                    "Это исследовательские испытания BasicSim с синтетическим наблюдением занятости. Перенос этой миссии в CARLA и на реальные датчики ещё не проверен.",
                    1700,
                    29,
                    MUTED,
                )
            return im

        def frame(self, index):
            seconds = index / FPS
            scene, offset = 0, 0
            for scene, duration in enumerate(DURATIONS):
                if seconds < offset + duration:
                    break
                offset += duration
            elapsed = seconds - offset
            im = self.card(scene == 4) if scene in (0, 4) else self.chapter(scene, elapsed)
            if scene in (1, 2, 3):
                d = ImageDraw.Draw(im)
                text(
                    d,
                    (65, 1032),
                    "AVLite TaskRunner + BasicSim physics  ·  ускоренный replay  ·  положение между замерами интерполировано",
                    20,
                    MUTED,
                )
            fade = min(1.0, elapsed / 0.35, (DURATIONS[scene] - elapsed) / 0.35)
            if fade < 1:
                im = Image.blend(Image.new("RGB", (W, H), BG), im, max(0, fade))
            d = ImageDraw.Draw(im)
            d.rectangle((0, H - 5, int(W * seconds / sum(DURATIONS)), H), fill=GREEN)
            return im

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("report", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        film = Film(args.report)
        frames = FPS * sum(DURATIONS)
        preview_times = (2, 15, 26, 40, 52, 64, 79, 84)
        previews = []
        for t in preview_times:
            im = film.frame(round(t * FPS))
            im.save(args.output / f"preview-{t:02d}.jpg", quality=92)
            previews.append(im.resize((640, 360)))
        board = Image.new("RGB", (1280, 1440), BG)
        for i, preview in enumerate(previews):
            board.paste(preview, ((i % 2) * 640, (i // 2) * 360))
        board.save(args.output / "storyboard.jpg", quality=92)
        film.frame(40 * FPS).save(args.output / "poster.jpg", quality=95)
        filename = args.output / "avlite_mission_recovery.mp4"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-threads",
            "2",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(filename),
        ]
        with (args.output / "ffmpeg.log").open("w") as stderr:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=stderr)
            try:
                for i in range(frames):
                    process.stdin.write(film.frame(i).tobytes())
                    if i % (FPS * 8) == 0:
                        print(f"Rendered {i // FPS}/{sum(DURATIONS)} seconds", flush=True)
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError("ffmpeg failed; see ffmpeg.log")
            except BaseException:
                process.kill()
                process.wait()
                raise
        inputs = (
            "extensions/report.json",
            "extensions/credit/report.json",
            "correlated/manifests.json",
            "correlated/report.json",
            "independent/report.json",
            "environment.json",
        )
        metadata = dict(
            source="Recorded AVLite BasicSim telemetry; no new vehicle simulation during rendering",
            language="Russian",
            audio=False,
            resolution=[W, H],
            fps=FPS,
            duration=sum(DURATIONS),
            interpolation="Linear between recorded positions; unwrapped angle interpolation; time accelerated",
            input_sha256={
                p: hashlib.sha256((args.report / p).read_bytes()).hexdigest() for p in inputs
            },
            renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            chapters=[
                dict(start=sum(DURATIONS[:i]), seconds=duration, title=title)
                for i, (duration, title) in enumerate(
                    zip(
                        DURATIONS,
                        (
                            "Introduction",
                            "Earlier decision replay",
                            "Terminal goal changes",
                            "Passenger reply delay",
                            "Results and limitations",
                        ),
                    )
                )
            ],
        )
        (args.output / "manifest.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
        )
        print(filename, flush=True)

    if __name__ == "__main__":
        main()

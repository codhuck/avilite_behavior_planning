"""Render recorded CARLA poses and telemetry; this never runs a new policy trial."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    import math
    import queue
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT.parent), str(ROOT)]
    FPS, SPEED = 30, 3.0
    CW, CH = 1536, 864
    W, H = 1920, 1080
    BG, PANEL, TEXT, MUTED = "#101923", "#1b2936", "#f2f5f8", "#afbdcb"
    GREEN, BLUE, RED, AMBER = "#6be0a7", "#79bcff", "#ff8c83", "#ffd17b"
    FONT = Path("/usr/share/fonts/truetype/dejavu")
    FONTS = {}
    CLIPS = {
        "normal": "layout-301-open-survival_diffusion-41.json",
        "baseline": "layout-301-tight_deadline-diffusion-41.json",
        "guided": "layout-301-tight_deadline-survival_diffusion-41.json",
        "slowdown": "layout-301-slowdown-survival_diffusion-41.json",
    }

    def font(size, bold=False):
        key = size, bold
        if key not in FONTS:
            FONTS[key] = ImageFont.truetype(
                str(FONT / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size
            )
        return FONTS[key]

    def text(draw, xy, value, size=26, color=TEXT, bold=False):
        draw.text(xy, str(value), font=font(size, bold), fill=color)

    class Track:
        def __init__(self, path, trial):
            self.path, self.trial = path, trial
            self.raw = json.loads(path.read_text())
            self.trace = self.raw["trace"]
            self.times = np.array([s["time"] for s in self.trace])
            self.x = np.array([s["x"] for s in self.trace])
            self.y = np.array([s["y"] for s in self.trace])
            self.yaw = np.unwrap([s["yaw"] for s in self.trace])
            self.end = float(self.raw["simulated_seconds"])
            self.dispatch = next(e for e in self.raw["events"] if e["event"] == "dispatch")
            self.forecasts = [e for e in self.raw["events"] if e["event"] == "completion_forecast"]
            self.handover = next(e["time"] for e in self.raw["events"] if e["event"] == "handover")
            self.deadline = trial["deadline"]
            self.frames = math.ceil(self.end / SPEED * FPS) + 1
            if not np.isfinite(np.r_[self.times, self.x, self.y, self.yaw]).all() or np.any(
                np.diff(self.times) <= 0
            ):
                raise ValueError("Invalid replay telemetry")

        def pose(self, now):
            return tuple(
                float(np.interp(now, self.times, values)) for values in (self.x, self.y, self.yaw)
            )

        def sample(self, now):
            index = max(
                0, min(len(self.trace) - 1, np.searchsorted(self.times, now, side="right") - 1)
            )
            return self.trace[index]

        def forecast(self, now):
            return next((e for e in reversed(self.forecasts) if e["time"] <= now + 1e-6), None)

        def terminal(self, now):
            return now >= self.end - 1e-6

    class Encoder:
        def __init__(self, path, width=W, height=H):
            self.path = path
            self.process = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{width}x{height}",
                    "-framerate",
                    str(FPS),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-threads",
                    "2",
                    str(path),
                ],
                stdin=subprocess.PIPE,
            )
            self.count = 0

        def write(self, frame):
            self.process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            self.count += 1

        def close(self):
            self.process.stdin.close()
            if self.process.wait() != 0:
                raise RuntimeError(f"Encoding failed: {self.path}")

    def capture(tracks, output, port, preview=False):
        import carla
        from check_parking_carla import PAD

        client = carla.Client("localhost", port)
        client.set_timeout(60)
        existing = client.get_world()
        if any(
            a.type_id.startswith(("vehicle.", "walker.", "sensor.")) for a in existing.get_actors()
        ):
            raise RuntimeError("Dedicated empty CARLA server required")
        world = client.generate_opendrive_world(PAD)
        before = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, 0.05
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        weather = carla.WeatherParameters.ClearNoon
        weather.sun_altitude_angle, weather.sun_azimuth_angle = 60, 45
        world.set_weather(weather)
        owned, camera, encoder = [], None, None
        manifest = dict(
            mode="CARLA RGB rendering of previously recorded poses, not a new closed-loop trial",
            server=client.get_server_version(),
            camera_resolution=[CW, CH],
            fps=FPS,
            playback_speed=SPEED,
            quality="Epic (server launch)",
            physics_enabled_during_replay=False,
            pose_mapping="world x=logged x+40; y=-logged y; yaw=-logged yaw",
            vertical_pose="flat pad; height obtained by settling the same vehicle; source has no z/pitch/roll",
            originals=json.loads((output / "capture.json").read_text()).get("originals", {})
            if (output / "capture.json").exists()
            else {},
        )
        try:
            bp = world.get_blueprint_library().find("vehicle.audi.a2")
            if bp.has_attribute("color"):
                bp.set_attribute("color", "32,110,180")
            vehicle = world.spawn_actor(bp, carla.Transform(carla.Location(x=40, z=0.4)))
            owned.append(vehicle)
            vehicle.apply_control(carla.VehicleControl(brake=1))
            for _ in range(30):
                world.tick()
            z = vehicle.get_transform().location.z
            vehicle.set_simulate_physics(False)
            cam_bp = world.get_blueprint_library().find("sensor.camera.rgb")
            for key, value in {
                "image_size_x": CW,
                "image_size_y": CH,
                "fov": 70,
                "sensor_tick": 0.05,
                "enable_postprocess_effects": "True",
                "motion_blur_intensity": 0.0,
            }.items():
                if cam_bp.has_attribute(key):
                    cam_bp.set_attribute(key, str(value))
            camera_pose = carla.Transform(
                carla.Location(x=54, y=14, z=26), carla.Rotation(pitch=-53.8, yaw=-90)
            )
            camera = world.spawn_actor(cam_bp, camera_pose)
            owned.append(camera)
            frames = queue.Queue()
            camera.listen(frames.put)
            matrix = np.array(camera_pose.get_inverse_matrix())
            focal = CW / (2 * math.tan(math.radians(70) / 2))

            def project(x, y, height=0.08):
                a = matrix @ np.array([x + 40, -y, height, 1.0])
                if a[0] <= 0:
                    raise ValueError("Map overlay behind camera")
                return (CW / 2 + focal * a[1] / a[0], CH / 2 - focal * a[2] / a[0])

            def frame_for(frame_id):
                while True:
                    item = frames.get(timeout=40)
                    if item.frame == frame_id:
                        return Image.fromarray(
                            np.frombuffer(item.raw_data, np.uint8).reshape(CH, CW, 4)[:, :, :3][
                                :, :, ::-1
                            ]
                        )
                    if item.frame > frame_id:
                        raise RuntimeError("Camera skipped requested frame")

            for _ in range(12):
                world.tick()
            for name, track in tracks.items():
                path = output / "source" / (name + ".mp4")
                vehicle.set_transform(carla.Transform(carla.Location(x=40, y=0, z=z)))
                for _ in range(4):
                    world.tick()
                encoder = Encoder(path, CW, CH)
                total = 1 if preview else track.frames
                for i in range(total):
                    now = min(track.end, i * SPEED / FPS)
                    x, y, yaw = track.pose(now)
                    vehicle.set_transform(
                        carla.Transform(
                            carla.Location(x=x + 40, y=-y, z=z),
                            carla.Rotation(yaw=-math.degrees(yaw)),
                        )
                    )
                    frame_id = world.tick()
                    # RGB readback is pipelined. Hold this recorded pose while
                    # later render ticks make its requested image available.
                    for _ in range(3):
                        world.tick()
                    frame = frame_for(frame_id)
                    draw = ImageDraw.Draw(frame)
                    # These are labelled overlays from the trial specification, not detections.
                    for j, (entry, offset) in enumerate(
                        zip(track.trial["entries"], track.trial["offsets"])
                    ):
                        gx, gy = entry + offset[0], offset[1]
                        points = [
                            project(gx + dx, gy + dy)
                            for dx, dy in [(-1.8, -3), (1.8, -3), (1.8, 3), (-1.8, 3), (-1.8, -3)]
                        ]
                        color = GREEN if track.dispatch["option"] == f"bay_{j}" else "#d9e5ed"
                        draw.line(points, fill=color, width=4, joint="curve")
                        px, py = project(gx, gy + 3.6)
                        draw.rounded_rectangle(
                            (px - 24, py - 17, px + 24, py + 21), radius=5, fill=BG
                        )
                        text(draw, (px - 12, py - 16), chr(65 + j), 24, color, True)
                    stop = np.searchsorted(track.times, now, side="right")
                    points = [project(track.x[k], track.y[k]) for k in range(0, stop, 5)]
                    if len(points) > 1:
                        draw.line(points, fill=BLUE, width=3)
                    text(
                        draw,
                        (22, 20),
                        "A/B — заданные места • линия — пройденный путь",
                        21,
                        "#ffffff",
                    )
                    encoder.write(frame)
                    if i == 0:
                        frame.save(output / "source" / (name + "-preview.png"))
                    if i % 200 == 0:
                        print("render", name, i, "/", total, flush=True)
                encoder.close()
                encoder = None
                manifest["originals"][name] = dict(
                    file=str(track.path),
                    sha256=hashlib.sha256(track.path.read_bytes()).hexdigest(),
                    frames=total,
                    recorded_result=track.raw["reason"],
                    recorded_end=track.end,
                )
                (output / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n")
                if preview:
                    break
        finally:
            if encoder is not None:
                encoder.close()
            if camera is not None and camera.is_listening:
                camera.stop()
            for actor in reversed(owned):
                if actor.is_alive:
                    actor.destroy()
            world.tick()
            world.apply_settings(before)

    def load_tracks(input_dir):
        protocol = json.loads((input_dir / "protocol.json").read_text())
        summary = json.loads((input_dir / "summary.json").read_text())
        if not summary["complete"]:
            raise ValueError("Complete source cohort required")
        trials = {(t["layout_seed"], t["case"]): t for t in protocol["trials"]}
        result = {}
        for key, filename in CLIPS.items():
            path = input_dir / filename
            record = json.loads(path.read_text())
            result[key] = Track(path, trials[record["layout_seed"], record["case"]])
        return result

    def wrap(draw, xy, value, width, size=26, color=TEXT, bold=False):
        line, y = "", xy[1]
        for word in value.split():
            test = (line + " " + word).strip()
            if line and draw.textlength(test, font=font(size, bold)) > width:
                text(draw, (xy[0], y), line, size, color, bold)
                y += size + 12
                line = word
            else:
                line = test
        text(draw, (xy[0], y), line, size, color, bold)
        return y + size + 12

    def base(title, subtitle):
        image = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(image)
        text(d, (32, 24), title, 36, TEXT, True)
        text(d, (32, 76), subtitle, 23, MUTED)
        d.line((32, 112, W - 32, 112), fill="#344757", width=2)
        text(
            d,
            (32, 1028),
            "CARLA • воспроизведение записанных траекторий • 3× • без нового запуска планировщика",
            21,
            MUTED,
        )
        return image

    def card(title, subtitle, details, accent=BLUE):
        image = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(image)
        d.rectangle((85, 150, 95, 850), fill=accent)
        text(d, (135, 150), "AVLite / CARLA", 26, accent, True)
        y = wrap(d, (135, 245), title, 1620, 58, TEXT, True)
        y = wrap(d, (138, y + 42), subtitle, 1580, 34, MUTED)
        wrap(d, (138, max(650, y + 60)), details, 1570, 30, TEXT)
        text(
            d,
            (135, 940),
            "Записанные проезды • камера CARLA • пояснения по фактической телеметрии",
            24,
            MUTED,
        )
        return image

    def status(track, now):
        if track.terminal(now):
            return (
                ("ПАРКОВКА ЗАВЕРШЕНА", GREEN)
                if track.raw["state"] == "COMPLETE"
                else ("ДЕДЛАЙН ПРЕВЫШЕН", RED)
            )
        if now < track.handover:
            return ("ПОДЪЕЗД И РАСЧЁТ ПУТИ", BLUE)
        return "ВЫПОЛНЕНИЕ МАНЁВРА", AMBER

    def reason(track, now, kind):
        if track.terminal(now):
            return (
                "Манёвр завершён в пределах срока."
                if track.raw["state"] == "COMPLETE"
                else "Время закончилось. В исходном проезде сработала остановка по дедлайну."
            )
        if now < track.handover:
            return "Поиск парковочного пути идёт параллельно подъезду. Перед передачей управления машина останавливается."
        if kind == "slowdown" and now >= 30:
            return "Тяга снижена до 55%. Прогноз обновляется по движению, но не отменяет и не перестраивает манёвр."
        return (
            "AVLite выполняет найденный манёвр. Модель каждые 5 секунд оценивает оставшееся время."
        )

    def dashboard(draw, track, now, x, y, width=430):
        s = track.sample(now)
        label, color = status(track, now)
        text(draw, (x, y), label, 23, color, True)
        text(draw, (x, y + 55), "Время / дедлайн", 23, MUTED)
        text(
            draw,
            (x, y + 88),
            f"{min(now, track.end):05.1f} / {track.deadline:.0f} с",
            38,
            TEXT,
            True,
        )
        text(draw, (x, y + 156), "Скорость по записи", 22, MUTED)
        text(draw, (x, y + 190), f"{s['speed'] * 3.6:.2f} км/ч", 32, TEXT, True)
        text(draw, (x, y + 254), "Выбор планировщика", 22, MUTED)
        target = chr(65 + int(track.dispatch["option"].split("_")[-1]))
        text(draw, (x, y + 288), f"Место {target} • полный поиск", 25, TEXT)
        text(draw, (x, y + 328), f"Подъезд: {track.dispatch['speed']:.1f} м/с", 24, MUTED)
        draw.line((x, y + 384, x + width, y + 384), fill="#3a4c5d", width=2)
        f = track.forecast(now)
        text(draw, (x, y + 414), "ПРОГНОЗ МОДЕЛИ", 23, BLUE, True)
        if not f or track.terminal(now):
            wrap(
                draw,
                (x, y + 462),
                "Оценка появится после передачи управления."
                if not f
                else "Итог показан по фактической записи.",
                width,
                26,
                MUTED,
            )
        else:
            text(draw, (x, y + 460), f"{f['median_seconds']:.1f} с до завершения", 29, TEXT, True)
            text(
                draw, (x, y + 505), f"Шанс успеть: {100 * f['deadline_probability']:.0f}%", 27, TEXT
            )
            text(draw, (x, y + 550), f"Обновлён {now - f['time']:.1f} с назад", 22, MUTED)
            wrap(
                draw,
                (x, y + 602),
                "Это оценка, а не гарантия. Прогноз сам не меняет управление.",
                width,
                22,
                MUTED,
            )

    class Reader:
        def __init__(self, path):
            import cv2

            self.cv2 = cv2
            self.cap = cv2.VideoCapture(str(path))
            self.frame = None

        def next(self):
            ok, frame = self.cap.read()
            if ok:
                self.frame = Image.fromarray(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB))
            if self.frame is None:
                raise RuntimeError("Missing camera recording")
            return self.frame

        def close(self):
            self.cap.release()

    def compose(tracks, output, kinds=None):
        specs = [
            (
                "01_parking_forecast",
                "normal",
                "Прогноз времени во время парковки",
                "Диффузия + прогноз • конфигурация 301 • срок 120 с",
            ),
            (
                "02_deadline_comparison",
                "comparison",
                "Два метода при одинаковом сроке",
                "Одинаковая конфигурация 301 • одинаковый контроллер • срок 85 с",
            ),
            (
                "03_unexpected_slowdown",
                "slowdown",
                "Неожиданное замедление: предел текущего метода",
                "Диффузия + прогноз • конфигурация 301 • срок 120 с",
            ),
        ]
        manifest_path = output / "videos.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
        for filename, kind, title, subtitle in specs:
            if kinds and kind not in kinds:
                continue
            keys = ["baseline", "guided"] if kind == "comparison" else [kind]
            selected = [tracks[k] for k in keys]
            readers = [Reader(output / "source" / (k + ".mp4")) for k in keys]
            encoder = Encoder(output / (filename + ".mp4"))
            if kind == "comparison":
                intro = card(
                    title,
                    "Слева — обычная диффузия. Справа — та же модель с прогнозом времени.",
                    "Оба выбрали место A, полный поиск и подъезд 2 м/с. Разница исходов не доказывает пользу прогноза; это два записанных запуска.",
                )
            elif kind == "slowdown":
                intro = card(
                    title,
                    "На 30-й секунде тяга уменьшается до 55%. Будущий сбой модели неизвестен.",
                    "Прогноз наблюдает за движением. Автоматического перепланирования оставшейся миссии здесь ещё нет.",
                    AMBER,
                )
            else:
                intro = card(
                    title,
                    "Планировщик выбирает место, усилие поиска и скорость подъезда.",
                    "В исходном проезде AVLite управлял машиной, CARLA рассчитывала физику. Здесь воспроизводится записанная траектория.",
                )
            for _ in range(3 * FPS):
                encoder.write(intro)
            total = max(t.frames for t in selected)
            last = None
            try:
                for i in range(total):
                    now = i * SPEED / FPS
                    image = base(title, subtitle)
                    for j, (track, reader) in enumerate(zip(selected, readers)):
                        frame = reader.next()
                        if kind == "comparison":
                            image.paste(
                                frame.resize((920, 518), Image.Resampling.LANCZOS),
                                (30 + j * 950, 185),
                            )
                        else:
                            image.paste(
                                frame.resize((1400, 788), Image.Resampling.LANCZOS), (24, 132)
                            )
                    d = ImageDraw.Draw(image)
                    if kind == "comparison":
                        for j, track in enumerate(selected):
                            x = 30 + j * 950
                            text(
                                d,
                                (x, 132),
                                "ОБЫЧНАЯ ДИФФУЗИЯ" if j == 0 else "ДИФФУЗИЯ + ПРОГНОЗ ВРЕМЕНИ",
                                26,
                                BLUE if j == 0 else GREEN,
                                True,
                            )
                            label, color = status(track, now)
                            text(d, (x, 725), label, 26, color, True)
                            text(
                                d,
                                (x, 773),
                                f"Время: {min(now, track.end):05.1f} / 85 с",
                                32,
                                TEXT,
                                True,
                            )
                            text(
                                d,
                                (x, 824),
                                f"Скорость: {track.sample(now)['speed'] * 3.6:.2f} км/ч",
                                24,
                                MUTED,
                            )
                            text(
                                d,
                                (x, 862),
                                f"Выбранный подъезд: {track.dispatch['speed']:.1f} м/с",
                                24,
                                MUTED,
                            )
                            f = track.forecast(now)
                            if f and not track.terminal(now):
                                text(
                                    d,
                                    (x, 902),
                                    f"Оценка времени до финиша: {f['median_seconds']:.1f} с",
                                    23,
                                    MUTED,
                                )
                        text(
                            d,
                            (32, 942),
                            "Выбранные параметры совпали; причинный выигрыш от прогноза здесь не установлен.",
                            22,
                            MUTED,
                        )
                        text(
                            d,
                            (32, 972),
                            "Серия с коротким сроком: обычная диффузия 2/5 • с прогнозом 3/5. Выборка мала.",
                            24,
                            TEXT,
                        )
                    else:
                        d.rounded_rectangle((1442, 132, 1896, 920), radius=12, fill=PANEL)
                        dashboard(d, selected[0], now, 1460, 157, 414)
                        wrap(d, (32, 945), reason(selected[0], now, kind), 1825, 25, TEXT)
                    if kind == "slowdown" and now >= 30:
                        d.rounded_rectangle((48, 205, 695, 253), radius=6, fill="#563823")
                        text(d, (64, 214), "С 30 с: тяга 55% • изменение среды", 24, AMBER, True)
                    encoder.write(image)
                    last = image
                    if i in {int(total * 0.33), int(total * 0.75), total - 1}:
                        image.save(output / (filename + f"-frame-{i}.jpg"), quality=92)
                    if i % 300 == 0:
                        print("compose", filename, i, "/", total, flush=True)
                for _ in range(2 * FPS):
                    encoder.write(last)
                if kind == "comparison":
                    endcard = card(
                        "Разные исходы при одинаковом выборе",
                        f"Обычная диффузия: остановка по дедлайну. С прогнозом: парковка за {selected[1].end:.2f} с.",
                        "Причина разницы времени не установлена. В серии — 2/5 против 3/5; нужны повторения с контролем вариативности исполнения.",
                        GREEN,
                    )
                elif kind == "normal":
                    endcard = card(
                        "Парковка завершена",
                        f"{selected[0].end:.1f} с при дедлайне 120 с. В исходной записи — без столкновений.",
                        "Учёт движения улучшает прогноз в обычных условиях. Это пока одна парковочная задача, а не вся миссия.",
                        GREEN,
                    )
                else:
                    endcard = card(
                        "Срок превышен — задача не выполнена",
                        "При замедлении прогноз оказался слишком оптимистичным.",
                        "Нужен следующий шаг: заранее менять оставшуюся миссию, пока ещё доступен выполнимый запасной вариант.",
                        RED,
                    )
                for _ in range(5 * FPS):
                    encoder.write(endcard)
            finally:
                for reader in readers:
                    reader.close()
                encoder.close()
            manifest = [entry for entry in manifest if entry["file"] != filename + ".mp4"]
            manifest.append(
                dict(
                    file=filename + ".mp4",
                    frames=encoder.count,
                    duration=encoder.count / FPS,
                    source_clips=keys,
                    playback_speed=SPEED,
                    sha256=hashlib.sha256((output / (filename + ".mp4")).read_bytes()).hexdigest(),
                )
            )
            manifest.sort(key=lambda entry: entry["file"])
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--port", type=int, default=2010)
        parser.add_argument(
            "--mode", choices=["preview", "capture", "compose", "all"], default="all"
        )
        parser.add_argument("--clips", nargs="+", choices=list(CLIPS), default=list(CLIPS))
        parser.add_argument("--videos", nargs="+", choices=["normal", "comparison", "slowdown"])
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "source").mkdir(exist_ok=True)
        tracks = load_tracks(args.input)
        for name, track in tracks.items():
            shutil.copy2(track.path, args.output / "source" / track.path.name)
        if args.mode in {"preview", "capture", "all"}:
            capture(
                {k: tracks[k] for k in args.clips},
                args.output,
                args.port,
                preview=args.mode == "preview",
            )
        if args.mode in {"compose", "all"}:
            compose(tracks, args.output, args.videos)

    if __name__ == "__main__":
        main()

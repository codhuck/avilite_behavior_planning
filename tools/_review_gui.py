"""Read-only parking handover view for the isolated AVLite review process."""


def mission_rows(history):
    """Keep short-lived events even when two transitions share a simulation tick."""
    return [
        (f"{event['time']:.2f} s", event["state"], event["planner"] or "—")
        for index, event in enumerate(history)
        if not index
        or event["state"] != history[index - 1]["state"]
        or event["planner"] != history[index - 1]["planner"]
    ]


if __name__ == "__main__":
    from tkinter import ttk

    from avlite.__main__ import main
    from avlite.c60_apps import c61_app_strategy
    from avlite.c60_apps.c68_paths import ConfigPaths

    # AVLite 0.6.7 constructs even hidden panes. Its global pane only accepts
    # built-in planner names. Keep the native XY view for custom routes.
    if hasattr(c61_app_strategy, "PlotStrategy"):
        from avlite.plugins.p60_visualizer_tk.p66_plot_views import GlobalPlanPlot

        registry = c61_app_strategy.PlotStrategy.registry
        if registry.get("GlobalPlanPlot") is GlobalPlanPlot:
            del registry["GlobalPlanPlot"]

        if (ConfigPaths.startup_profile() or "").startswith("mission-"):

            class MissionReviewPlot(c61_app_strategy.PlotStrategy):
                label = "Parking mission"

                def __init__(self, root):
                    super().__init__(root)
                    self.configure(padding=12)
                    self.title = ttk.Label(self, font=("TkDefaultFont", 14, "bold"))
                    self.title.pack(anchor="w")
                    self.detail = ttk.Label(self)
                    self.detail.pack(anchor="w", pady=(4, 10))
                    self.table = ttk.Treeview(
                        self,
                        columns=("time", "stage", "planner"),
                        show="headings",
                        height=5,
                        selectmode="none",
                    )
                    for key, name, width in (
                        ("time", "Sim time", 75),
                        ("stage", "Stage", 115),
                        ("planner", "Active planner", 178),
                    ):
                        self.table.heading(key, text=name, anchor="w")
                        self.table.column(key, width=width, minwidth=60)
                    self.table.pack(fill="both", expand=True)
                    self.summary = ttk.Label(self)
                    self.summary.pack(anchor="w", pady=(8, 0))
                    self.reset()

                def reset(self):
                    self.title.configure(text="Parking mission")
                    self.detail.configure(text="Press Start to follow the handover.")
                    self.summary.configure(text="")
                    self.table.delete(*self.table.get_children())
                    self.rows = []

                def plot(self):
                    ex = self.root.exec
                    tasks = getattr(getattr(ex, "task_runner", None), "tasks", ())
                    mission = next(
                        (t for t in tasks if type(t).__name__ == "ParkingMissionTask"), None
                    )
                    if mission is None or not mission.history:
                        if self.rows:
                            self.reset()
                        return
                    history = list(mission.history)
                    self.title.configure(text=type(ex.local_planner).__name__)
                    self.detail.configure(
                        text=f"{mission.reason.replace('_', ' ').capitalize()}   ·   "
                        f"{ex.ego_state.velocity:.2f} m/s"
                    )
                    rows = mission_rows(history)
                    if self.rows == rows:
                        return
                    self.rows = rows
                    self.table.delete(*self.table.get_children())
                    for row in rows:
                        self.table.see(self.table.insert("", "end", values=row))
                    event = next((r for r in reversed(history) if "world_speed_mps" in r), None)
                    self.summary.configure(
                        text=(
                            f"{event['space']}   ·   Handover at {event['time']:.2f} s\n"
                            f"Ego {event['ego_speed_mps']:.3f} m/s   ·   BasicSim {event['world_speed_mps']:.3f} m/s"
                            if event
                            else ""
                        )
                    )

    main()

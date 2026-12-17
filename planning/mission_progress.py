"""Read-only progress diagnostics for the 20 Hz detour experiment."""


def waiting_cause(row):
    """Classify a stopped tick without granting any permission to move."""
    if row["state"] != "RUNNING" or row["arrival"]:
        return "terminal"
    if abs(row["speed"]) > 0.02 or abs(row["observed_speed"]) > 0.02:
        return "moving"
    if row["outage"]:
        return "sensor_loss"
    if not row["branch_active"]:
        return "approach"
    e = row["recovery"]
    if e.get("blocked"):
        status = e.get("candidate", {}).get("status")
        if status == "occupied":
            return "both_blocked"
        if status != "clear" or e.get("margin") is None or e["margin"] < 1:
            return "no_confirmed_exit"
        if row["unresolved"] or e["occupied"] < 40:
            return "confirming"
        if row["veto"]:
            ids = {t["id"] for t in row["tracks"]}
            if ids.isdisjoint(row["veto"]):
                return "lost_lead"
            return "traffic"
        return "confirming"
    if row["entry"]["status"] != "clear" or row["streak"] < 6:
        return "confirming"
    if row["action"] == "follow" and (row["sent_accel"] or 0) > 0:
        return "no_motion"
    return "holding"


class ProgressMonitor:
    """Observe consecutive evidence. A warning never releases a veto or ends a drive."""

    def __init__(self, hz):
        self.hz = hz
        self.last = None
        self.cause = None
        self.streak = 0
        self.first = {}
        self.stopped = 0
        self.longest = 0
        self.still = 0
        self.blocked = 0

    def update(self, row):
        cause = waiting_cause(row)
        contiguous = self.last is not None and row["frame"] == self.last + 1
        if not contiguous or self.cause != cause:
            self.streak = 0
        self.last, self.cause = row["frame"], cause
        self.streak += 1
        if not contiguous or cause in ("terminal", "moving"):
            self.still = 0
        if cause not in ("terminal", "moving"):
            self.still += 1
            self.stopped += 1
            self.longest = max(self.longest, self.still)
        if cause == "both_blocked":
            self.blocked += 1
        if cause in ("lost_lead", "no_motion") and self.streak >= 2 * self.hz:
            self.first.setdefault(cause, row["time"])

    def summary(self):
        return dict(
            stopped_s=self.stopped / self.hz,
            longest_stop_s=self.longest / self.hz,
            both_blocked_s=self.blocked / self.hz,
            lost_lead_s=self.first.get("lost_lead"),
            no_motion_s=self.first.get("no_motion"),
            last_cause=self.cause,
        )

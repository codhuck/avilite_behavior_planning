Title: Add a guarded stack replacement boundary to local executors

Tasks that select a new planning stack need an executor-owned publication point.
This change serializes replacement with Sync ticks and permits Async replacement
only after its workers exit. Startup is delivered once per reset. Explicit
invalidation prevents a previous command from being reused before the replacement
perception/planning stages run. Executors without a local publication protocol
reject the operation.

The tests cover startup/reset, stale-data gating and a stopped Async executor
with a worker still alive. This does not add remote ROS stack publication or
change the requirement to stop the vehicle before a planner handover.

Prepared against 1df512a3718d78a4d737e07178a9db03cf5d4f05. Local execution-suite
and plugin integration results are in docs/validation/core-review-20261126.md
in the community plugin repository. Not submitted.

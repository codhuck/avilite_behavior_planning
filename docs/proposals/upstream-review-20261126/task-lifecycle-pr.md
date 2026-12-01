Title: Add ordered task lifecycle hooks to SyncExecuter

Parking missions need to refresh observations before replanning, keep braking
active when scheduled tasks are disabled, and restore their approach planner
before reset. They previously depended on a plugin-specific executor.

This change adds four optional TaskStrategy callbacks and explicit required-phase
validation. Sync calls them under its execution lock. Command filtering runs on
every simulation step, including ticks without a new controller result; an
exception invalidates the held command. Async and remote executors reject tasks
requiring unsupported phases during assembly.

Core does not choose a stop command or implement parking. The planning plugin
supplies its vehicle-specific filter, while other domains can provide their own.
Ordinary tasks without lifecycle requirements retain their existing schedule.

Apply after patches 01–03 against pinned AVLite 0.6.7. The lifecycle tests cover
ordering, shared frames, disabled tasks, callback errors, reset and unsupported
worker executors. Plugin validation also drives all three parking types through
the normal AVLite factory using SyncExecuter.

Prepared locally; not submitted. Detailed results are in
docs/validation/majid-followup-20261201.md in the plugin repository.

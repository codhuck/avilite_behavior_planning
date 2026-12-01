Title: Share optional environment observations between perception and planning

Independent perception and planning plugins currently need one another's local
classes to exchange signal and crossing observations. This proposal adds shared
immutable base/snapshot types, canonical road messages and an optional typed PM
field cleared on reset. Producers declare named observation capabilities; the
existing requirement matcher accepts these alongside enum capabilities.

Snapshots preserve capture time, coordinate frame, source and evidence origin.
A marker's tracking identity is separate from its map association. Unknown
states remain explicit. Recognition, association, fusion and driving decisions
remain in strategies/plugins.

Tests cover serialization, custom marker subclasses, capability matching and PM
reset. An independent producer using only core types is consumed by the planning
plugin without copying its classes. Stock AVLite retains the plugin fallback.

Prepared against 1df512a3718d78a4d737e07178a9db03cf5d4f05. Naming, capability
ownership and richer signal/sign semantics are review decisions. This is not a
claim of sensor recognition performance or complete ROS transport. Not submitted.

"""COLREGs geometry and the encounter context.

* `classifier`: re-exported from `encounter.py`, the only place that defines the encounter classes
* `geometry`: CPA quantities, room for the required turn, ship-domain margins
* `context`: `EncounterContext` and its states

Observation, reward and metrics all read the one `EncounterContext` of each step, so they can never
disagree about the class or the risk.
"""

from encounter import (  # noqa: F401
    BEING_OVERTAKEN,
    CLASSES,
    CROSSING,
    HEAD_ON,
    NONE,
    OVERTAKING,
    EncounterClassifier,
    classify,
    crossing_side,
    one_hot,
)

from colregs.context import (  # noqa: F401
    CLEARING,
    ENGAGED,
    GIVE_WAY_CLASSES,
    IDLE,
    ContextManager,
    EncounterContext,
    compliant_turn_sense,
)

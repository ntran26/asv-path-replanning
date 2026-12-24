"""The reward.

```
r_t =  w_pf*r_pf + w_prog*r_prog + w_exist*r_exist + w_smooth*r_smooth
     + w_obs*r_obs + w_bnd*r_bnd + w_dom*r_dom + w_COL*r_col + r_term
```

* `config`: coefficients, checked when they are created
* `terms`: every term as a function of `(state, ctx, cfg)`
* `reward`: weighted sum, clipping of groups, breakdown per step
* `audit`: sums and ranges of the terms over an episode
"""

from reward.audit import TermAudit, compliance_cost_ratio  # noqa: F401
from reward.config import DEFAULT, RewardConfig  # noqa: F401
from reward.reward import RewardBreakdown, RewardFunction  # noqa: F401
from reward.terms import RewardState  # noqa: F401

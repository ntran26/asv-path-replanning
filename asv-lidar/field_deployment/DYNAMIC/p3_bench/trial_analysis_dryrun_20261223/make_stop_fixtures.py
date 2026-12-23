"""Three bridge runs ended by each automatic stop (goal, pose lost, path end), written by the real
`FrameHandler` on synthetic telemetry through `p3_stop_tests.Case` (the 20 m leg (5,2)-(5,22),
--stop-at-goal, --safety off).  Inputs for the trial-analysis dry run of 2026-12-23.

    cd field_deployment/DYNAMIC
    python p3_bench/trial_analysis_dryrun_20261223/make_stop_fixtures.py <out_dir>

The release times of these runs are synthetic seconds, not `time.perf_counter()`, so their
command-path latencies are meaningless.
"""
import os
import sys

out = sys.argv[1]
sys.path.insert(0, os.getcwd())
import p3_stop_tests as st  # noqa: E402
import p3_bridge as pb  # noqa: E402

pb.source_hashes = lambda: {}
policy = pb.Policy()
pb.Policy = lambda *a, **k: policy
st.OUT = out
STEP = st.STEP

c = st.Case("fx-goal")
k = 0
while c.h.goal_k is None and k < 80:
    c.frame(0.5 * k, 0.0, STEP * k)
    k += 1
for j in range(6):                       # coasting past the goal, slowing
    c.frame(0.5 * (k + j), 0.0, STEP * (k - 1) + 0.2 * (j + 1) * (0.8 ** j))
print("goal", c.h.goal_k, c.h.stopped)

c = st.Case("fx-pose-lost")
for k in range(10):
    c.frame(0.5 * k, 0.0, STEP * k)
for k in range(10, 16):
    c.frame(0.5 * k, 0.0, 0.0, fresh=False)
print("pose lost", c.h.stopped)

c = st.Case("fx-path-end")
for k in range(65):
    c.frame(0.5 * k, -1.9 * min(1.0, k / 20.0), STEP * k)
print("path end", c.h.stopped)

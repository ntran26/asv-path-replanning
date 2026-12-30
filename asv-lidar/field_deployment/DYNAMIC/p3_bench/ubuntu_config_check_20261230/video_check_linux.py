"""src/test_asv.py unchanged, with the backslash in a run's recorded baseline path read as a slash (Linux).  Run from static_dynamic_obstacles."""
import sys
sys.path.insert(0, "src")
import trained_runs, test_asv
read = trained_runs.frozen_baseline
def on_linux(config):
    base = config.get("baseline_config") or {}
    return read({**config, "baseline_config": {**base, "path": (base.get("path") or "").replace("\\", "/")}})
trained_runs.frozen_baseline = on_linux
sys.exit(test_asv.main())

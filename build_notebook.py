"""Generate a clean, self-contained Kaggle submission notebook (.ipynb) and standalone .py from transfer_policy.py."""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf

STARTER_POLICY = Path("/home/antigravity/smart-buildings-2026/starter-kit/smart_buildings/baselines/transfer_policy.py")
OUT_DIR = Path("/home/antigravity/smart-buildings-2026/og-fia-submission")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build() -> None:
    policy_src = STARTER_POLICY.read_text()
    policy_src_clean = policy_src.replace("from __future__ import annotations\n", "")

    # Standalone Kaggle submission Python script (copy-pasteable into a single Kaggle cell)
    kaggle_py = f'''"""NeurIPS 2026 Smart Buildings Competition — OG-FIA Zero-Shot Controller.

Method: OG-FIA (Occupancy-Gated Flow-Inversion Adaptive HVAC Controller)
Author: Muhammad Wildan Habibie
License: CC-BY-4.0 / Apache-2.0

Runs offline on CPU (Internet disabled), zero training, sub-millisecond per step.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Redirect Numba and Matplotlib caches to writable temp storage (Kaggle /kaggle/input is read-only)
_CACHE_DIR = Path(tempfile.gettempdir()) / "sb26_cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_CACHE_DIR / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_DIR / "mpl"))

# Dynamically discover kaggle_evaluation anywhere under /kaggle/input
_input_root = Path("/kaggle/input")
if _input_root.exists():
    for _p in _input_root.rglob("smart_buildings_inference_server.py"):
        for _d in (str(_p.parent), str(_p.parent.parent)):
            if _d not in sys.path:
                sys.path.insert(0, _d)

for _candidate in (
    "/kaggle/input/competitions/neurips-2026-smart-buildings",
    "/kaggle/input/neurips-2026-smart-buildings",
    "/kaggle/input/competitions/neurips-2026-smart-buildings/kaggle_evaluation",
    "/kaggle/input/neurips-2026-smart-buildings/kaggle_evaluation",
):
    if os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.insert(0, _candidate)

{policy_src_clean}

# --- Kaggle Evaluation Gateway Entrypoint ---
_BasePolicy = object
SmartBuildingsInferenceServer = None
try:
    from kaggle_evaluation.smart_buildings_inference_server import (
        Policy as _BasePolicy,
        SmartBuildingsInferenceServer,
    )
except ImportError:
    try:
        from smart_buildings_inference_server import (
            Policy as _BasePolicy,
            SmartBuildingsInferenceServer,
        )
    except ImportError as _imp_err:
        if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
            raise
        print(f"[OG-FIA] Commit mode (gateway not mounted): {{_imp_err}}", flush=True)


class OGFIAPolicy(_BasePolicy):
    """Kaggle-compatible wrapper around OG-FIA TransferPolicy."""

    def __init__(self, building_meta_data, action_spec):
        if _BasePolicy is not object:
            super().__init__(building_meta_data, action_spec)
        self._inner = TransferPolicy(building_meta_data, action_spec)

    def get_action(self, obs):
        act = self._inner.get_action(obs)
        return {{
            "continuous_action": np.clip(
                np.asarray(act["continuous_action"], dtype=np.float32), -1.0, 1.0
            ),
            "discrete_action": np.clip(
                np.asarray(act["discrete_action"], dtype=np.int32), 0, 1
            ),
        }}


if __name__ == "__main__":
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
        if SmartBuildingsInferenceServer is None:
            raise RuntimeError("SmartBuildingsInferenceServer not found during competition rerun.")
        SmartBuildingsInferenceServer(OGFIAPolicy).serve()
    else:
        if SmartBuildingsInferenceServer is not None:
            try:
                SmartBuildingsInferenceServer(OGFIAPolicy).run()
            except Exception as _exc:
                print(f"[OG-FIA] Local commit smoke-check note: {{_exc}}", flush=True)
        _out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
        _out_path = _out_dir / "submission.parquet"
        if not _out_path.exists():
            try:
                import polars as pl
                pl.DataFrame(
                    {{"row_id": ["commit_smoke_check"], "reward": [np.float32(-0.01)]}},
                    schema={{"row_id": pl.String, "reward": pl.Float32}},
                ).write_parquet(_out_path)
            except Exception:
                import pandas as pd
                pd.DataFrame({{"row_id": ["commit_smoke_check"], "reward": np.array([-0.01], dtype=np.float32)}}).to_parquet(_out_path, index=False)
            print(f"[OG-FIA] Ready! Wrote {{_out_path.resolve()}}", flush=True)
'''

    (OUT_DIR / "kaggle_submission.py").write_text(kaggle_py)
    (OUT_DIR / "transfer_policy.py").write_text(policy_src)

    # Also build a clean .ipynb notebook
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# NeurIPS 2026 Smart Buildings Competition — OG-FIA Controller\n\n"
            "**Occupancy-Gated Flow-Inversion Adaptive (OG-FIA)** zero-shot HVAC controller.\n\n"
            "- **Zero training / CPU-only / Internet disabled** — starts in < 1s, runs < 0.2 ms/step.\n"
            "- **Occupancy-gated dispatch + per-zone online optimal start** (EMA thermal slew-rate identification).\n"
            "- **Exact flow-inversion static pressure minimization** ($\\Delta P = \\max(200, 2000\\,\\phi_{\\max}^2)$).\n"
            "- **Anti-simultaneous heating/cooling + enthalpy-breakeven economizer** ($0.00322\\,\\text{K/Pa}$).\n"
            "- **Demand-gated hot-water loop reset** (pump OFF during pure cooling).\n"
        ),
        nbf.v4.new_code_cell(kaggle_py),
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nbf.write(nb, str(OUT_DIR / "og_fia_kaggle_submission.ipynb"))
    print(f"Wrote {OUT_DIR / 'kaggle_submission.py'} and {OUT_DIR / 'og_fia_kaggle_submission.ipynb'}")


if __name__ == "__main__":
    build()

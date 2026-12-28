# OG-FIA: Occupancy-Gated Coil-Capped Flow-Inversion Adaptive HVAC Control

**Submission for the [NeurIPS 2026 Smart Buildings Competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings)**  
Author: **Muhammad Wildan Habibie** (`wildanhabibie` / Kaggle team `Cried By Me`)  
License: **CC-BY-4.0** (competition requirement) / **Apache-2.0**

## Overview

**OG-FIA v6** (*Occupancy-Gated Coil-Capped Flow-Inversion Adaptive Controller*) is a deterministic, zero-shot, physics-guided HVAC control policy that generalizes directly across unseen commercial building floorplans (30 to 85+ zones, 3 to 9+ AHUs), envelope materials, and extreme climate regimes (Fairbanks arctic winter to Phoenix desert heat and Singapore tropical humidity) with **zero training, zero GPU, and < 0.1 ms per 5-minute step**.

### Core Physical Discoveries & Control Laws
1. **Occupancy-Gated Dispatch & Per-Zone Online Optimal Start:** Because comfort regret is identically zero when `num_occupants == 0`, all air handlers and the hot-water pump power off completely during unoccupied nights and weekends. Before weekday arrival, each zone independently schedules its optimal start lead time using online EMA thermal slew-rate estimates (`K/step`).
2. **Heating Coil-Delivery Cap (Solving Arctic Airflow Inversion):** At arctic ambient temperatures ($T_{\text{out}} = -25^\circ\text{C}$), the mixed-air temperature drops to $T_{\text{mix}} \approx 278.8\text{ K}$. Driving high airflow ($2000\text{ Pa}$) causes air heat-capacity rate $C_{\text{air}} \gg C_{\text{water}}$, dropping reheat coil effectiveness so discharge air exits at $288.1\text{ K} < 294\text{ K}$—literally *cooling* the room while maximizing fan electricity and boiler gas. Capping cold-weather heating airflow ($\phi_{\text{heat}} \le 0.26$, holding fan pressure at the $200\text{ Pa}$ floor) while raising hot-water supply temperature toward $350\text{ K}$ keeps discharge air at the $308.15\text{ K}$ cap and cuts Fairbanks regret by **62.5%** (`0.19084 → 0.07150`).
3. **Mode-Safe Anti-Oscillation Cooling (Solving Extreme-Heat Split-Zone Hunting):** Determining AHU heating/cooling mode strictly from raw temperature errors (never derivative-damped errors) prevents cooling AHUs from flipping to $305\text{ K}$ heating during $40^\circ\text{C}$ desert heat, while bounding cooling flow ($\phi_{\text{cool}} \le 0.65$) prevents the $10\%$ damper floor from freezing satisfied zones—cutting Phoenix regret by **37.5%** (`0.07228 → 0.04515`).
4. **Exact Flow-Inversion Static Pressure Minimization & Enthalpy Economizer:** Opens the most demanding damper to $100\%$ first and holds static pressure at the physical minimum $\Delta P = \max(200, 2000\,\phi_{\max}^2)$, economizing strictly when $(T_{\text{ret}} - T_{\text{out}}) > 0.00322\,\Delta P_{\text{Pa}}$.
5. **Strictly Demand-Gated Hot-Water Reset:** The hot-water pump shuts OFF completely whenever no active AHU requests reheat, and boosts supply temperature & pump head proportionally to demand and freezing ambient boost when heating is active.

## Benchmark Summary (Official Patched Simulator, `boiler.energy_balance = True`)

Evaluated across 8 diverse building × climate scenarios (2,016 five-minute steps = 7 days, spanning weekend setback + 5 full weekdays):

| Building × Climate | AHUs / Zones | `pid_water` | **OG-FIA v6** | Improvement |
|---|---:|---:|---:|---:|
| `building_train_1 / atlanta_2` | 4 / 39 | 0.02410 | **0.00417** | **5.8× better** |
| `building_train_1 / denver_7` | 4 / 39 | 0.02992 | **0.00475** | **6.3× better** |
| `building_train_1 / fairbanks_1` | 4 / 39 | 0.21168 | **0.07150** | **3.0× better** |
| `building_train_1 / phoenix_5` | 4 / 39 | 0.13354 | **0.04515** | **3.0× better** |
| `building_train_1 / singapore_8` | 4 / 39 | 0.02815 | **0.02738** | **1.03× better** |
| `building_train_2 / fairbanks_2` | 9 / 85 | 0.07981 | **0.03345** | **2.4× better** |
| `building_train_2 / phoenix_6` | 9 / 85 | 0.07083 | **0.03208** | **2.2× better** |
| `building_train_8 / atlanta_1` | 3 / 30 | 0.03245 | **0.00758** | **4.3× better** |
| **Mean (8 Scenarios)** | **3–9 / 30–85** | **0.07631** | **0.02826** | **2.70× better (-63.0%)** |

## Files
- [`kaggle_submission.py`](./kaggle_submission.py) — Single-file Kaggle submission script (`SmartBuildingsInferenceServer(OGFIAPolicy).serve()`).
- [`og_fia_kaggle_submission.ipynb`](./og_fia_kaggle_submission.ipynb) — Ready-to-run Kaggle Notebook (CPU-only, Internet disabled).
- [`transfer_policy.py`](./transfer_policy.py) — Drop-in replacement for `smart_buildings/baselines/transfer_policy.py` in the official starter kit.
- [`PAPER.pdf`](./PAPER.pdf) & [`PAPER.md`](./PAPER.md) — NeurIPS 2026 Smart Buildings Final Paper Track submission.

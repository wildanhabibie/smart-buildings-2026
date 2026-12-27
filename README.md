# OG-FIA: Occupancy-Gated Flow-Inversion Adaptive HVAC Control

**Submission for the [NeurIPS 2026 Smart Buildings Competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings)**  
Author: **Muhammad Wildan Habibie** (`wildanhabibie`)  
License: **CC-BY-4.0** (competition requirement) / **Apache-2.0**

## Overview

**OG-FIA** (*Occupancy-Gated Flow-Inversion Adaptive Controller*) is a zero-shot, physics-guided HVAC control policy that generalizes directly across unseen commercial building floorplans, envelope materials, HVAC topologies, and extreme climate regimes (Fairbanks arctic winter to Phoenix desert heat and Singapore tropical humidity) with **zero training, zero GPU, and < 0.1 ms per 5-minute step**.

### Five Core Physical Mechanisms
1. **Occupancy-Gated Dispatch & Per-Zone Online Optimal Start:** Because comfort regret is strictly zero when `num_occupants == 0`, all air handlers and the hot-water pump power off completely during unoccupied nights and weekends. Prior to weekday arrival, each zone independently schedules its optimal start lead time using online exponentially-weighted thermal slew-rate estimates (`K/step`).
2. **Damped Anti-Windup Per-Zone PI Control:** Commercial VAV boxes deliver large thermal power relative to 5-minute room-air capacitance. OG-FIA combines low-gain area-scaled proportional loops, derivative braking (damping recovery overshoot), and a clamped anti-windup integrator that eliminates steady-state comfort droop without inducing limit-cycle oscillation.
3. **Exact Flow-Inversion Static Pressure Minimization:** Exploiting $\dot{V}_z = d_z \dot{V}_{\max,z}\sqrt{\Delta P / 2000}$ and convex fan power $P_{\text{fan}} \propto \Delta P^{3/2}$, OG-FIA opens the most demanding damper to 100% first and holds static pressure at the physical minimum $\Delta P = \max(200, 2000\,\phi_{\max}^2)$.
4. **Anti-Simultaneous Heating/Cooling & Enthalpy-Breakeven Economizer:** Pure-heating AHUs command maximum supply-air temperature ($305\text{ K}$) so the chiller never fights VAV reheat coils. Cooling AHUs glide $T_{\text{sa}}$ smoothly and draw outside air only when $(T_{\text{ret}} - T_{\text{out}}) > 0.00322\,\Delta P_{\text{Pa}}$.
5. **Strictly Demand-Gated Hot-Water Reset:** The hot-water pump runs *only* when at least one active AHU has open reheat valves (turning OFF completely in pure-cooling climates), resetting $T_{\text{hw}} \in [310, 350]\text{ K}$ smoothly against aggregate demand and air-side saturation.

## Files
- [`kaggle_submission.py`](./kaggle_submission.py) — Single-file Kaggle submission script (`SmartBuildingsInferenceServer(OGFIAPolicy).run()`).
- [`og_fia_kaggle_submission.ipynb`](./og_fia_kaggle_submission.ipynb) — Ready-to-run Kaggle Notebook (CPU-only, Internet disabled).
- [`transfer_policy.py`](./transfer_policy.py) — Drop-in replacement for `smart_buildings/baselines/transfer_policy.py` in the official starter kit.
- [`PAPER.md`](./PAPER.md) — NeurIPS 2026 Smart Buildings Final Paper Track writeup.

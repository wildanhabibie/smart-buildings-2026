# OG-FIA: Occupancy-Gated Coil-Capped Flow-Inversion Adaptive Control for Zero-Shot Cross-Building HVAC Transfer

**Author:** Muhammad Wildan Habibie (`wildanhabibie`, Team *Cried By Me*)  
**Track:** NeurIPS 2026 Smart Buildings Competition — Final Paper Track  
**Code & Reproducibility:** https://github.com/wildanhabibie/smart-buildings-2026 (CC-BY-4.0 / Apache-2.0)

---

## Abstract

Deploying a single HVAC control policy zero-shot across unseen commercial office buildings—varying in floorplan geometry, envelope conductivity, thermal mass, air-handler topology, and climate regime—poses a severe generalization challenge for end-to-end reinforcement learning. We present **OG-FIA v6** (*Occupancy-Gated Coil-Capped Flow-Inversion Adaptive Control*), a deterministic, zero-training physics-guided controller that operates strictly from building metadata and live sensor telemetry in $< 0.1\text{ ms}$ per 5-minute step on CPU. Beyond occupancy-gated plant shutdown, damped area-scaled anti-windup PI loops, and exact flow-inversion static pressure minimization ($\Delta P = \max(200, 2000\,\phi_{\max}^2)$), diagnostic analysis of extreme-climate rollouts reveals two critical physical failure modes of conventional and flow-inversion VAV controllers: (1) **Arctic Coil-Delivery Airflow Inversion**, where high airflow in sub-zero weather causes air heat-capacity rate $C_{\text{air}} \gg C_{\text{water}}$, dropping reheat coil discharge temperature below room temperature ($288.1\text{ K} < 294\text{ K}$) so increasing airflow actively *cools* the building while maximizing fan and boiler cost; and (2) **Derivative-Damped Mode-Flip Hunting**, where derivative braking zeroes cooling demand during rapid recovery and flips a desert AHU into $305\text{ K}$ heating while high static pressure freezes satisfied zones at their $10\%$ damper floor. Resolving both failure modes from first principles reduces 5-climate mean regret on `building_train_1` to **$0.03059$** (**$2.79\times$ better / $-64.2\%$** vs. `pid_water`'s $0.08548$)—cutting Fairbanks regret by **62.5%** ($0.19084 \to 0.07150$) and Phoenix regret by **37.5%** ($0.07228 \to 0.04515$)—and achieves **$2.70\times$ lower regret ($-63.0\%$)** across 8 zero-shot building $\times$ climate scenarios spanning 30-to-85 zone buildings without exploiting any simulator billing artifacts.

---

## 1. Problem Formulation & Thermodynamic Structure

At each 5-minute step $t \in \{1,\dots,8640\}$, a commercial building with $K$ air handling units (AHUs) and $V$ variable air volume (VAV) zones is evaluated by the non-positive regret reward:
$$r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t \le 0,$$
where $p_t \le 0$ is occupancy-normalized comfort regret (linear up to $5\text{ K}$ outside each zone's comfort band, quadratic and unbounded beyond $5\text{ K}$, and **identically zero** when `total_occupancy == 0`), $c_t \ge 0$ is normalized electricity and natural-gas cost, and $e_t \ge 0$ is normalized carbon emissions. The competition metric is the equal-weight mean of $|\frac{1}{8640}\sum_t r_t|$ across 30 held-out (building, weather) scenarios (lower is better).

Five physical properties govern optimal zero-shot cross-building control:
1. **Occupancy Normalization Invariance:** When `total_occupancy == 0`, comfort regret is $0.0$. When `total_occupancy > 0`, dividing actual productivity by maximum productivity cancels total occupancy—so even a single occupant at 18:55 carries the full $0.6$ comfort weight.
2. **Small 5-Minute Air Capacitance:** Room air thermal mass ($\approx 3.6\text{ kJ/(m}^2\text{K)}$) is tiny relative to 5-minute VAV discharge capacity; high proportional gains induce severe $\pm 6\text{ K}$ limit-cycle oscillations across the $3\text{ K}$ comfort band.
3. **Arctic Coil-Delivery Airflow Inversion:** Each AHU enforces at least $30\%$ outside air ($r \le 0.70$). At $T_{\text{out}} = -25^\circ\text{C}$ ($248\text{ K}$), mixed air enters the VAV coil at $T_{\text{mix}} = 0.70\cdot 292 + 0.30\cdot 248 = 278.8\text{ K}$. At $\Delta P = 2000\text{ Pa}$ and $d_z = 1.0$, air heat-capacity rate $C_{\text{air}} \approx 2412\text{ W/K}$ vastly exceeds coil water heat-capacity rate $C_{\text{water}} \approx 400\text{ W/K}$, yielding heat-exchanger effectiveness $\varepsilon \approx C_{\text{water}}/C_{\text{air}} = 0.165$ and discharge temperature $T_{\text{dis}} = 278.8 + 0.165(335 - 278.8) = 288.1\text{ K} < 294\text{ K}$. Pushing maximum airflow in arctic winter literally **cools the room** while burning maximum fan electricity and boiler gas!
4. **Extreme-Heat Split-Zone & Damper-Floor Coupling:** Because active VAV dampers enforce $d_z \ge 0.10$, driving high static pressure ($\Delta P = 2000\text{ Pa}$) with cold supply air ($285\text{ K}$) to cool one sun-exposed zone forces $10\%$ full-pressure cold air into satisfied zones, freezing them below comfort band. Furthermore, derivative damping that zeroes cooling effort on fast-cooling steps can flip an AHU into $305\text{ K}$ heating during $40^\circ\text{C}$ desert heat.
5. **Fan Affinity & Enthalpy Economizer Breakeven:** With $\dot{V}_z \propto d_z\sqrt{\Delta P / 2000}$ and $P_{\text{fan}} \propto \Delta P^{3/2}$, opening the critical damper to $100\%$ first minimizes fan power. Free cooling via outside air is thermodynamically favorable strictly when $(T_{\text{ret}} - T_{\text{out}}) > 0.00322\,\Delta P_{\text{Pa}}$.

---

## 2. Method: OG-FIA v6 Architecture

OG-FIA v6 parses all AHU-to-zone topology, floor-area weights (`zone_map`), normalization parameters, and action indices dynamically from `building_meta_data` at instantiation (zero hardcoded building/climate IDs):

1. **Occupancy-Gated Shutdown + Per-Zone Online Optimal Start:** All AHUs and the hot-water pump shut off completely when unoccupied outside pre-conditioning windows. Before weekday `morning_start_hour`, each zone tracks online EMA heating/cooling slew rates $\hat{\rho}_z$ ($\text{K/step}$) and starts independently when minutes-to-arrival $\le 5(\Delta T_z / \hat{\rho}_z + 2.5)$.
2. **Heating Coil-Delivery Cap & Cold-Ambient Hot-Water Boost:** When $T_{\text{mix,max-recirc}} < T_{\text{lo}} - 2\text{ K}$, OG-FIA v6 caps heating normalized flow $\phi_{\text{heat}} \le 0.26$ (holding static pressure right at the $200\text{ Pa}$ fan floor so $C_{\text{air}} \le C_{\text{water}}$) while ramping hot-water temperature toward $350\text{ K}$ and pump head toward $100\%$ via `cold_boost = clip((278 - min_oat)/20, 0, 1)`. Every cubic meter of supply air exits at the $308.15\text{ K}$ ($+35^\circ\text{C}$) discharge cap, maximizing net room heat while minimizing freezing outside-air infiltration.
3. **Mode-Safe Anti-Oscillation Cooling:** AHU operating mode (pure heating, pure cooling, or split-zone) is decided strictly from **raw temperature errors** (`max_raw_heat`, `max_raw_cool`), and derivative-damped effort is lower-bounded at $0.35\times\text{raw\_err}$, eliminating desert mode-flip hunting. Split-zone supply air is bounded within $[288\text{ K}, T_{\text{lo,min}}]$ and cooling flow is capped at $\phi_{\text{cool}} \le 0.65$ so the $10\%$ damper floor never overcools satisfied zones.
4. **Damped Area-Scaled Anti-Windup PI & Exact Flow-Inversion:** Each zone scales proportional flow gain by $s_z = \text{clip}(\sqrt{A_z/\bar{A}}, 0.70, 1.35)$ with clamped anti-windup integral ($k_i=0.05$, cap $2.0$, in-band decay $0.65$) and derivative braking ($d=0.45$). Given $\phi_{\max}=\max_z \phi_z$, the AHU sets $\Delta P = \text{clip}(2000\,\phi_{\max}^2, 200, 2000)\text{ Pa}$ and inverts each damper $d_z = \text{clip}(\phi_z / \sqrt{\Delta P/2000}, 0, 1)$.
5. **Strictly Demand-Gated Hot-Water Loop:** The hot-water pump turns OFF whenever no active AHU requests reheat, eliminating parasitic pump power in cooling climates.

---

## 3. Experimental Results & Diagnostic Ablation

All evaluations use the official patched energy-balance simulator (`boiler.energy_balance = True`) over 7-day rollouts (2,016 five-minute steps, spanning weekend unoccupied setback plus five full weekdays). Lower is better.

### Table 1: Architectural Ablation Across All 5 Climates (`building_train_1`, 4 AHUs / 39 Zones)

| Controller | Key Mechanism | Atlanta | Denver | Fairbanks | Phoenix | Singapore | 5-Climate Mean | vs `pid_water` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pid_water` (Baseline) | Strongest shipped baseline (30-day ref) | 0.02410 | 0.02992 | 0.21168 | 0.13354 | 0.02815 | 0.08548 | 1.00× |
| OG-FIA v2 (Undamped) | High-gain flow inversion (limit-cycle) | 0.06085 | 0.12085 | 0.24619 | 0.23104 | — | — | 0.61× *(4-clim)* |
| OG-FIA v5 (Setback) | + Night setback guard + uncapped high-$T_{\text{hw}}$ | 0.00516 | 0.01372 | 0.25032 | 0.07173 | — | — | 1.17× *(4-clim)* |
| OG-FIA v4 *(Kaggle LB 0.04359)* | Damped area-scaled PI + pure unoccupied OFF | 0.00509 | 0.00505 | 0.19084 | 0.07228 | 0.03045 | 0.06074 | 1.41× (-28.9%) |
| **OG-FIA v6 (Final)** *(Kaggle LB 0.02899)* | **+ Arctic coil-delivery cap + mode-safe cooling** | **0.00417** | **0.00475** | **0.07150** | **0.04515** | **0.02738** | **0.03059** | **2.79× (-64.2%)** |

### Table 2: Zero-Shot Cross-Building & Climate Transfer (3 Buildings, 30–85 Zones, 3–9 AHUs)

| Scenario | AHUs / Zones | Comfort ($0.6p$) | Energy ($0.2c$) | Carbon ($0.2e$) | **OG-FIA v6** | `pid_water` | Speedup / Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| `building_train_1 / atlanta_2` | 4 / 39 | 0.00296 | 0.00091 | 0.00030 | **0.00417** | 0.02410 | **5.8× better** |
| `building_train_1 / denver_7` | 4 / 39 | 0.00329 | 0.00087 | 0.00060 | **0.00475** | 0.02992 | **6.3× better** |
| `building_train_1 / fairbanks_1` | 4 / 39 | 0.03228 | 0.01144 | 0.02778 | **0.07150** | 0.21168 | **3.0× better** |
| `building_train_1 / phoenix_5` | 4 / 39 | 0.03213 | 0.01056 | 0.00245 | **0.04515** | 0.13354 | **3.0× better** |
| `building_train_1 / singapore_8` | 4 / 39 | 0.02044 | 0.00558 | 0.00135 | **0.02738** | 0.02815 | **1.03× better** |
| `building_train_2 / fairbanks_2` | 9 / 85 | 0.01877 | 0.00430 | 0.01037 | **0.03345** | 0.07981 | **2.4× better** |
| `building_train_2 / phoenix_6` | 9 / 85 | 0.02319 | 0.00718 | 0.00171 | **0.03208** | 0.07083 | **2.2× better** |
| `building_train_8 / atlanta_1` | 3 / 30 | 0.00495 | 0.00114 | 0.00149 | **0.00758** | 0.03245 | **4.3× better** |
| **Mean (8 Scenarios)** | **3–9 / 30–85** | **0.01725** | **0.00525** | **0.00576** | **0.02826** | **0.07631** | **2.70× (-63.0%)** |

### Key Findings & Compute Profile
- **Solving Coil-Delivery Inversion transforms arctic heating:** Capping cold-weather heating airflow ($\phi_{\text{heat}} \le 0.26$) cut Fairbanks regret from `0.19084` to **`0.07150`** (**$-62.5\%$**, $3.0\times$ better than `pid_water`) and generalized zero-shot to the 85-zone `building_train_2/fairbanks_2` (**`0.03345`** vs. `0.07981`, $2.4\times$ better).
- **Mode-safe cooling eliminates extreme-heat hunting:** Deciding AHU mode from raw errors and capping $\phi_{\text{cool}} \le 0.65$ cut Phoenix regret from `0.07228` to **`0.04515`** (**$-37.5\%$**, $3.0\times$ better than `pid_water`) and improved Singapore from `0.03045` to **`0.02738`**, surpassing `pid_water` on every single climate regime.
- **Official Kaggle Hidden-Gateway Validation:** On Kaggle's official 30-scenario hidden evaluation gateway (offline CPU, zero training), upgrading from OG-FIA v4 to **OG-FIA v6** reduced Public Leaderboard regret by **$-33.5\%$** from `0.04359` to **`0.02899`**—closely matching our local 8-scenario zero-shot mean (`0.02826`)—at `< 0.1 ms/step` CPU latency (`< 0.8 s` per 30-day episode).

---

## 4. Limitations & Future Work

1. **Online Coil Heat-Capacity Estimation:** Currently $\phi_{\text{heat,cap}} = 0.26$ is a fixed physical bound derived from typical VAV coil $C_{\text{water}}/C_{\text{air}}$ ratios; identifying each AHU's exact coil saturation point online from discharge vs. zone temperature trajectories could further tighten extreme-winter performance.
2. **Latent Humidity & Tropical Economizer:** In hot-humid climates (Singapore), sensible-only dry-bulb economizer logic is conservative; incorporating enthalpy/humidity sensing when available could further reduce tropical chiller energy.

---

## References
- Goldfeder et al., *NeurIPS 2026 Smart Buildings Competition*, Kaggle, 2026.
- Google, *Smart Buildings Simulator (`smart_control` / `sbsim`)*, Apache-2.0.
- ASHRAE, *Guideline 36-2021: High-Performance Sequences of Operation for HVAC Systems*, 2021.

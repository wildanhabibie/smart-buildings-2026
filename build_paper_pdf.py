"""Generate publication-quality figures and NeurIPS-style PAPER.pdf for OpenReview."""
from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/home/antigravity/smart-buildings-2026/og-fia-submission")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig1() -> Path:
    """Dual-panel: (A) Arctic Coil-Delivery Inversion physics, (B) Ablation progression."""
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel A: Analytical Arctic Coil-Delivery Airflow Inversion (OAT = -25 C = 248 K)
    phi = np.linspace(0.08, 1.0, 200)
    t_zone = 294.0
    t_out = 248.15  # -25 C
    t_mix = 0.70 * 292.0 + 0.30 * t_out  # 278.84 K
    c_air_max = 2412.0  # W/K at phi=1.0 (2000 Pa, damper=1.0)
    c_water_v4 = 400.0
    t_hw_v4 = 335.0
    c_water_v6 = 520.0
    t_hw_v6 = 350.0

    c_air = c_air_max * phi
    eff_v4 = np.minimum(1.0, c_water_v4 / c_air) * 0.85
    t_dis_v4 = np.minimum(308.15, t_mix + eff_v4 * (t_hw_v4 - t_mix))
    q_net_v4 = c_air * (t_dis_v4 - t_zone) / 1000.0  # kW

    eff_v6 = np.minimum(1.0, c_water_v6 / c_air) * 0.90
    t_dis_v6 = np.minimum(308.15, t_mix + eff_v6 * (t_hw_v6 - t_mix))
    q_net_v6 = c_air * (t_dis_v6 - t_zone) / 1000.0  # kW

    ax1.axhline(t_zone, color="#475569", ls="--", lw=1.1, label="Zone Setpoint (294 K)")
    ax1.plot(phi, t_dis_v4, color="#dc2626", lw=2.0, label="Uncapped VAV (v4: T_hw=335 K)")
    ax1.plot(phi, t_dis_v6, color="#0f766e", lw=2.2, label="Coil-Capped (v6: T_hw=350 K)")
    ax1.axvspan(0.08, 0.26, color="#ccfbf1", alpha=0.55, label="OG-FIA v6 Operating Band (φ ≤ 0.26)")
    ax1.annotate(
        "Airflow Inversion:\nT_dis = 288 K < 294 K\n(Cools room!)",
        xy=(0.85, 287.6),
        xytext=(0.56, 298.5),
        fontsize=7.8,
        color="#991b1b",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.2),
    )
    ax1.annotate(
        "v6 Peak Heat\n(308.15 K cap)",
        xy=(0.24, 308.15),
        xytext=(0.45, 308.6),
        fontsize=7.8,
        color="#115e59",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#115e59", lw=1.1),
    )
    ax1.set_title("(a) Arctic Coil-Delivery Inversion (OAT = −25 °C)", fontsize=10, fontweight="bold", pad=8)
    ax1.set_xlabel("Normalized Zone Airflow φ")
    ax1.set_ylabel("VAV Discharge Air Temp T_dis (K)")
    ax1.set_ylim(279, 313)
    ax1.set_xlim(0.08, 1.0)
    ax1.grid(axis="y", ls=":", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.94)

    # Panel B: Ablation across climates on building_train_1
    climates = ["Atlanta", "Denver", "Fairbanks", "Phoenix", "Singapore"]
    pid = [0.02410, 0.02992, 0.21168, 0.13354, 0.02815]
    v4 = [0.00509, 0.00505, 0.19084, 0.07228, 0.03045]
    v6 = [0.00417, 0.00475, 0.07150, 0.04515, 0.02738]

    x = np.arange(len(climates))
    w = 0.26
    ax2.bar(x - w, pid, w, label="pid_water (Baseline)", color="#94a3b8", edgecolor="#475569", lw=0.6)
    ax2.bar(x, v4, w, label="OG-FIA v4 (Kaggle LB 0.04359)", color="#f59e0b", edgecolor="#b45309", lw=0.6)
    ax2.bar(x + w, v6, w, label="OG-FIA v6 (Final)", color="#0f766e", edgecolor="#115e59", lw=0.6)

    for i, val in enumerate(v6):
        ax2.text(x[i] + w, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#115e59")

    ax2.set_title("(b) 5-Climate Regret Ablation (building_train_1, Lower is Better)", fontsize=10, fontweight="bold", pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(climates)
    ax2.set_ylabel("Mean Per-Step Regret |r̄|")
    ax2.set_ylim(0, 0.245)
    ax2.grid(axis="y", ls=":", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)

    plt.tight_layout(w_pad=2.2)
    out_path = FIG_DIR / "fig1_coil_inversion_ablation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig2() -> Path:
    """Zero-shot cross-building & climate transfer with C/E/G component breakdown."""
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    scenarios = [
        "B1 / Atlanta\n(39z)",
        "B1 / Denver\n(39z)",
        "B1 / Fairbanks\n(39z)",
        "B1 / Phoenix\n(39z)",
        "B1 / Singapore\n(39z)",
        "B2 / Fairbanks\n(85z)",
        "B2 / Phoenix\n(85z)",
        "B8 / Atlanta\n(30z)",
    ]
    pid = np.array([0.02410, 0.02992, 0.21168, 0.13354, 0.02815, 0.07981, 0.07083, 0.03245])
    c_v6 = np.array([0.00296, 0.00329, 0.03228, 0.03213, 0.02044, 0.01877, 0.02319, 0.00495])
    e_v6 = np.array([0.00091, 0.00087, 0.01144, 0.01056, 0.00558, 0.00430, 0.00718, 0.00114])
    g_v6 = np.array([0.00030, 0.00060, 0.02778, 0.00245, 0.00135, 0.01037, 0.00171, 0.00149])
    tot_v6 = c_v6 + e_v6 + g_v6

    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=300)
    x = np.arange(len(scenarios))
    w = 0.35

    ax.bar(x - w / 2, pid, w, label="pid_water (Baseline Total)", color="#cbd5e1", edgecolor="#475569", lw=0.7)
    ax.bar(x + w / 2, c_v6, w, label="OG-FIA v6: Comfort (0.6p)", color="#0f766e", edgecolor="#115e59", lw=0.5)
    ax.bar(x + w / 2, e_v6, w, bottom=c_v6, label="OG-FIA v6: Energy (0.2c)", color="#0284c7", edgecolor="#0369a1", lw=0.5)
    ax.bar(x + w / 2, g_v6, w, bottom=c_v6 + e_v6, label="OG-FIA v6: Carbon (0.2e)", color="#f59e0b", edgecolor="#b45309", lw=0.5)

    for i in range(len(scenarios)):
        gain = pid[i] / tot_v6[i]
        ax.text(
            x[i] + w / 2,
            tot_v6[i] + 0.004,
            f"{gain:.1f}×",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#0f766e",
        )

    ax.set_title("Zero-Shot Cross-Building & Climate Transfer (30–85 Zones, 3–9 AHUs; Mean 2.70× / −63.0% vs pid_water)", fontsize=10, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=8.5)
    ax.set_ylabel("Mean Per-Step Regret |r̄| (Lower is Better)")
    ax.set_ylim(0, 0.238)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, fontsize=8, frameon=True, framealpha=0.92)

    plt.tight_layout()
    out_path = FIG_DIR / "fig2_cross_building.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_html(fig1: Path, fig2: Path) -> Path:
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>OG-FIA: Occupancy-Gated Coil-Capped Flow-Inversion Adaptive Control</title>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.78in;
  }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 9.8pt;
    line-height: 1.42;
    color: #111827;
    margin: 0;
  }}
  .title-block {{
    text-align: center;
    border-top: 2.5px solid #111827;
    border-bottom: 1px solid #111827;
    padding: 12px 6px 10px 6px;
    margin-bottom: 14px;
  }}
  h1 {{
    font-size: 15.2pt;
    line-height: 1.22;
    margin: 0 0 8px 0;
    font-weight: 700;
  }}
  .authors {{
    font-size: 10pt;
    margin: 2px 0;
    font-weight: 600;
  }}
  .affil {{
    font-size: 8.8pt;
    color: #374151;
    margin: 2px 0;
  }}
  .abstract {{
    margin: 0 18px 14px 18px;
    padding: 8px 12px;
    background: #f8fafc;
    border-left: 3px solid #0f766e;
    font-size: 9.1pt;
    text-align: justify;
  }}
  .abstract-title {{
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 8.5pt;
    color: #0f766e;
    margin-bottom: 4px;
  }}
  h2 {{
    font-size: 11.2pt;
    margin: 13px 0 5px 0;
    border-bottom: 0.75px solid #cbd5e1;
    padding-bottom: 2px;
    color: #0f172a;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    margin: 9px 0 3px 0;
    color: #0f766e;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 6px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 8px 0;
    padding-left: 18px;
  }}
  li {{
    margin-bottom: 3.5px;
    text-align: justify;
  }}
  .eq {{
    text-align: center;
    margin: 7px 0;
    font-style: italic;
    font-size: 9.8pt;
  }}
  code {{
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 0.5px 3px;
    border-radius: 2px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 10px 0;
    font-size: 8.3pt;
    page-break-inside: avoid;
  }}
  th, td {{
    padding: 4px 5px;
    border-bottom: 0.6px solid #cbd5e1;
    text-align: right;
  }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{
    text-align: left;
  }}
  thead th {{
    border-top: 1.5px solid #111827;
    border-bottom: 1px solid #111827;
    background: #f8fafc;
    font-weight: 700;
  }}
  tr.highlight {{
    background: #f0fdfa;
    font-weight: 700;
  }}
  tr.highlight td {{
    border-top: 1px solid #0f766e;
    border-bottom: 1.5px solid #111827;
  }}
  .figure {{
    margin: 10px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .figure img {{
    width: 100%;
    max-width: 6.9in;
    height: auto;
    border: 0.5px solid #e2e8f0;
  }}
  .caption {{
    font-size: 8.4pt;
    color: #334155;
    margin-top: 4px;
    text-align: justify;
  }}
  .refs {{
    font-size: 8.6pt;
    line-height: 1.35;
  }}
  .refs li {{
    margin-bottom: 3px;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1>OG-FIA: Occupancy-Gated Coil-Capped Flow-Inversion Adaptive Control for Zero-Shot Cross-Building HVAC Transfer</h1>
  <div class="authors">Muhammad Wildan Habibie</div>
  <div class="affil">NeurIPS 2026 Smart Buildings Competition — Final Paper Track &nbsp;|&nbsp; Team: <i>Cried By Me</i></div>
  <div class="affil">Open-Source Code (CC-BY-4.0 / Apache-2.0): https://github.com/wildanhabibie/smart-buildings-2026</div>
</div>

<div class="abstract">
  <div class="abstract-title">Abstract</div>
  Deploying a single HVAC control policy zero-shot across unseen commercial office buildings—varying in floorplan geometry, envelope conductivity, thermal mass, air-handler topology, and climate regime—poses a severe generalization challenge for end-to-end reinforcement learning. We present <b>OG-FIA v6</b> (<i>Occupancy-Gated Coil-Capped Flow-Inversion Adaptive Control</i>), a deterministic, zero-training physics-guided controller that operates strictly from building metadata and live sensor telemetry in &lt; 0.1 ms per 5-minute step on CPU. Beyond occupancy-gated plant shutdown, damped area-scaled anti-windup PI loops, and exact flow-inversion static pressure minimization (ΔP = max(200, 2000 φ<sub>max</sub><sup>2</sup>)), diagnostic analysis of extreme-climate rollouts reveals two critical physical failure modes of conventional and flow-inversion VAV controllers: (1) <b>Arctic Coil-Delivery Airflow Inversion</b>, where excessive airflow in sub-zero weather causes air heat-capacity rate C<sub>air</sub> ≫ C<sub>water</sub>, dropping reheat coil discharge temperature below room temperature (288.1 K &lt; 294 K) so increasing airflow actively <i>cools</i> the zone while maximizing fan and boiler cost; and (2) <b>Derivative-Damped Mode-Flip Hunting</b>, where derivative braking zeroes cooling effort during rapid recovery and flips a desert AHU into 305 K heating while high static pressure freezes satisfied zones at their 10% damper floor. Resolving both failure modes from first principles reduces 5-climate mean regret on <code>building_train_1</code> to <b>0.03059</b> (<b>2.79× better / −64.2%</b> vs. <code>pid_water</code>'s 0.08548)—cutting Fairbanks regret by <b>62.5%</b> (0.19084 → 0.07150) and Phoenix regret by <b>37.5%</b> (0.07228 → 0.04515)—and achieves <b>2.70× lower regret (−63.0%)</b> across 8 zero-shot building × climate scenarios spanning 30-to-85 zone buildings without exploiting any simulator billing artifacts.
</div>

<h2>1. Problem Formulation &amp; Thermodynamic Structure</h2>
<p>
At each 5-minute step <i>t</i> ∈ {{1, …, 8640}}, a commercial building with <i>K</i> air handling units (AHUs) and <i>V</i> variable air volume (VAV) zones is evaluated by the non-positive regret reward:
</p>
<div class="eq">r<sub>t</sub> = 0.6 p<sub>t</sub> − 0.2 c<sub>t</sub> − 0.2 e<sub>t</sub> ≤ 0,</div>
<p>
where <i>p</i><sub>t</sub> ≤ 0 is occupancy-normalized comfort regret (linear up to 5 K outside each zone's comfort band, quadratic and unbounded beyond 5 K, and <b>identically zero</b> when <code>total_occupancy == 0</code>), <i>c</i><sub>t</sub> ≥ 0 is normalized electricity and natural-gas cost, and <i>e</i><sub>t</sub> ≥ 0 is normalized carbon emissions. The leaderboard metric is the equal-weight mean of |(1/8640) Σ<sub>t</sub> r<sub>t</sub>| across 30 held-out (building, weather) scenarios (lower is better). Five physical properties govern optimal zero-shot transfer:
</p>
<ol>
  <li><b>Occupancy Normalization Invariance:</b> When <code>total_occupancy == 0</code>, comfort regret is 0.0. Whenever <code>total_occupancy &gt; 0</code>, dividing actual productivity by maximum productivity cancels total occupancy—so even a single remaining occupant at 18:55 carries the full 0.6 comfort weight.</li>
  <li><b>Small 5-Minute Room Air Capacitance:</b> Commercial room air thermal mass (≈ 3.6 kJ/(m<sup>2</sup>·K)) is small relative to 5-minute VAV discharge capacity; high proportional gains induce severe ±6 K limit-cycle oscillations across the 3 K comfort band.</li>
  <li><b>Arctic Coil-Delivery Airflow Inversion:</b> Each active AHU enforces at least 30% outside air (<i>r</i> ≤ 0.70). At <i>T</i><sub>out</sub> = −25 °C (248 K), mixed air enters the VAV coil at <i>T</i><sub>mix</sub> = 0.70(292) + 0.30(248) = 278.8 K. At ΔP = 2000 Pa and <i>d</i><sub>z</sub> = 1.0, air heat-capacity rate <i>C</i><sub>air</sub> ≈ 2412 W/K vastly exceeds coil water heat-capacity rate <i>C</i><sub>water</sub> ≈ 400 W/K, yielding heat-exchanger effectiveness ε ≈ <i>C</i><sub>water</sub>/<i>C</i><sub>air</sub> = 0.165 and discharge temperature <i>T</i><sub>dis</sub> = 278.8 + 0.165(335 − 278.8) = <b>288.1 K &lt; 294 K</b>. Pushing maximum airflow in arctic winter literally <b>cools the room</b> while burning peak fan electricity and boiler gas.</li>
  <li><b>Extreme-Heat Split-Zone &amp; Damper-Floor Coupling:</b> Active VAV dampers enforce <i>d</i><sub>z</sub> ≥ 0.10. Driving ΔP = 2000 Pa with 285 K supply air to cool one sun-exposed zone forces 10% full-pressure cold air into satisfied zones, freezing them below comfort band. Moreover, derivative damping that zeroes cooling effort on fast-cooling steps flips the AHU into 305 K heating during 40 °C desert heat.</li>
  <li><b>Fan Affinity &amp; Enthalpy Economizer Breakeven:</b> With V̇<sub>z</sub> ∝ <i>d</i><sub>z</sub> √(ΔP/2000) and <i>P</i><sub>fan</sub> ∝ ΔP<sup>3/2</sup>, opening the critical damper to 100% first strictly minimizes fan power. Free cooling via outside air is thermodynamically favorable strictly when (<i>T</i><sub>ret</sub> − <i>T</i><sub>out</sub>) &gt; 0.00322 ΔP<sub>Pa</sub>.</li>
</ol>

<h2>2. Method: OG-FIA v6 Architecture</h2>
<p>
OG-FIA v6 parses all AHU-to-zone topology, floor-area weights (<code>zone_map</code>), sensor normalization parameters, and action indices dynamically from <code>building_meta_data</code> at instantiation (zero hardcoded building IDs, weather labels, or offline weights):
</p>
<ul>
  <li><b>Occupancy-Gated Shutdown &amp; Per-Zone Online Optimal Start:</b> All AHUs and the hot-water pump shut off completely when unoccupied outside pre-conditioning windows. Before weekday <code>morning_start_hour</code>, each zone maintains online EMA thermal slew-rate estimates ρ̂<sub>z</sub> (K/step) and activates independently when minutes-to-arrival ≤ 5(ΔT<sub>z</sub> / ρ̂<sub>z</sub> + 2.5).</li>
  <li><b>Heating Coil-Delivery Cap &amp; Cold-Ambient Hot-Water Boost:</b> Whenever <i>T</i><sub>mix,max-recirc</sub> &lt; <i>T</i><sub>lo</sub> − 2 K, OG-FIA v6 caps heating normalized flow φ<sub>heat</sub> ≤ 0.26—holding static pressure at the 200 Pa fan floor so <i>C</i><sub>air</sub> ≤ <i>C</i><sub>water</sub>—while boosting hot-water temperature toward 350 K and pump head toward 100% via <code>cold_boost = clip((278 − min_oat)/20, 0, 1)</code>. Every cubic meter of supply air exits at the 308.15 K (+35 °C) discharge cap, maximizing net room heating while minimizing freezing outside-air infiltration.</li>
  <li><b>Mode-Safe Anti-Oscillation Cooling:</b> AHU mode (pure heating, pure cooling, or split-zone) is decided strictly from <b>raw temperature errors</b> (<code>max_raw_heat</code>, <code>max_raw_cool</code>), and damped PI effort is lower-bounded at 0.35 × raw error, eliminating desert mode-flip hunting. Split-zone supply air is bounded within [288 K, <i>T</i><sub>lo,min</sub>] and cooling flow is capped at φ<sub>cool</sub> ≤ 0.65 so the 10% damper floor never freezes satisfied zones.</li>
  <li><b>Damped Area-Scaled Anti-Windup PI &amp; Exact Flow-Inversion:</b> Each zone scales flow gain by <i>s</i><sub>z</sub> = clip(√(<i>A</i><sub>z</sub>/Ā), 0.70, 1.35) with anti-windup integral (<i>k</i><sub>i</sub> = 0.05, cap 2.0, in-band decay 0.65) and derivative braking (<i>d</i> = 0.45). Given φ<sub>max</sub> = max<sub>z</sub> φ<sub>z</sub>, the AHU sets ΔP = clip(2000 φ<sub>max</sub><sup>2</sup>, 200, 2000) Pa and inverts dampers <i>d</i><sub>z</sub> = clip(φ<sub>z</sub> / √(ΔP/2000), 0, 1).</li>
  <li><b>Strictly Demand-Gated Hot-Water Dispatch:</b> The hot-water pump turns OFF whenever no active AHU requests reheat, eliminating parasitic pump electricity in cooling climates.</li>
</ul>

<div class="figure">
  <img src="file://{fig1}" alt="Arctic Coil Inversion and 5-Climate Ablation" />
  <div class="caption"><b>Figure 1:</b> (a) Analytical thermodynamics of VAV reheat at OAT = −25 °C: driving uncapped airflow (φ → 1.0, 2000 Pa) overwhelms coil water capacity (C<sub>air</sub> ≫ C<sub>water</sub>) and drops discharge temperature to 288 K &lt; 294 K, cooling the zone. Capping φ ≤ 0.26 at elevated T<sub>hw</sub> maintains the 308.15 K discharge cap. (b) Resulting regret reduction across all 5 climates on <code>building_train_1</code>.</div>
</div>

<h2>3. Experimental Results &amp; Diagnostic Ablation</h2>
<p>
All experiments use the official patched energy-balance simulator (<code>boiler.energy_balance = True</code>) over 7-day rollouts (2,016 five-minute steps, spanning weekend unoccupied setback plus five full weekdays). Lower is better.
</p>

<table>
  <thead>
    <tr>
      <th>Controller</th>
      <th>Key Architectural Mechanism</th>
      <th>Atlanta</th>
      <th>Denver</th>
      <th>Fairbanks</th>
      <th>Phoenix</th>
      <th>Singapore</th>
      <th>5-Clim Mean</th>
      <th>vs <code>pid_water</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>pid_water</code></td>
      <td>Strongest shipped baseline (30-day ref)</td>
      <td>0.02410</td><td>0.02992</td><td>0.21168</td><td>0.13354</td><td>0.02815</td><td>0.08548</td><td>1.00×</td>
    </tr>
    <tr>
      <td>OG-FIA v2</td>
      <td>Undamped high-gain flow inversion</td>
      <td>0.06085</td><td>0.12085</td><td>0.24619</td><td>0.23104</td><td>—</td><td>—</td><td>0.61× (4c)</td>
    </tr>
    <tr>
      <td>OG-FIA v5</td>
      <td>+ Night setback guard + uncapped T<sub>hw</sub></td>
      <td>0.00516</td><td>0.01372</td><td>0.25032</td><td>0.07173</td><td>—</td><td>—</td><td>1.17× (4c)</td>
    </tr>
    <tr>
      <td>OG-FIA v4</td>
      <td>Damped PI + pure OFF (Kaggle LB 0.04359)</td>
      <td>0.00509</td><td>0.00505</td><td>0.19084</td><td>0.07228</td><td>0.03045</td><td>0.06074</td><td>1.41× (−28.9%)</td>
    </tr>
    <tr class="highlight">
      <td>OG-FIA v6</td>
      <td>+ Arctic coil cap + mode-safe cooling (Kaggle LB 0.02899)</td>
      <td>0.00417</td><td>0.00475</td><td>0.07150</td><td>0.04515</td><td>0.02738</td><td>0.03059</td><td>2.79× (−64.2%)</td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="file://{fig2}" alt="Zero-Shot Cross-Building Transfer" />
  <div class="caption"><b>Figure 2:</b> Zero-shot transfer of OG-FIA v6 across three structurally distinct commercial buildings (<code>building_train_1</code>: 4 AHUs / 39 zones, <code>building_train_2</code>: 9 AHUs / 85 zones, <code>building_train_8</code>: 3 AHUs / 30 zones) and all five climate regimes, decomposed into Comfort (0.6p), Energy (0.2c), and Carbon (0.2e) regret.</div>
</div>

<table>
  <thead>
    <tr>
      <th>Scenario (Building / Climate)</th>
      <th>AHUs / Zones</th>
      <th>Comfort (0.6p)</th>
      <th>Energy (0.2c)</th>
      <th>Carbon (0.2e)</th>
      <th>OG-FIA v6</th>
      <th><code>pid_water</code></th>
      <th>Improvement</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>building_train_1 / atlanta_2</code></td><td>4 / 39</td><td>0.00296</td><td>0.00091</td><td>0.00030</td><td><b>0.00417</b></td><td>0.02410</td><td><b>5.8× better</b></td></tr>
    <tr><td><code>building_train_1 / denver_7</code></td><td>4 / 39</td><td>0.00329</td><td>0.00087</td><td>0.00060</td><td><b>0.00475</b></td><td>0.02992</td><td><b>6.3× better</b></td></tr>
    <tr><td><code>building_train_1 / fairbanks_1</code></td><td>4 / 39</td><td>0.03228</td><td>0.01144</td><td>0.02778</td><td><b>0.07150</b></td><td>0.21168</td><td><b>3.0× better</b></td></tr>
    <tr><td><code>building_train_1 / phoenix_5</code></td><td>4 / 39</td><td>0.03213</td><td>0.01056</td><td>0.00245</td><td><b>0.04515</b></td><td>0.13354</td><td><b>3.0× better</b></td></tr>
    <tr><td><code>building_train_1 / singapore_8</code></td><td>4 / 39</td><td>0.02044</td><td>0.00558</td><td>0.00135</td><td><b>0.02738</b></td><td>0.02815</td><td><b>1.03× better</b></td></tr>
    <tr><td><code>building_train_2 / fairbanks_2</code></td><td>9 / 85</td><td>0.01877</td><td>0.00430</td><td>0.01037</td><td><b>0.03345</b></td><td>0.07981</td><td><b>2.4× better</b></td></tr>
    <tr><td><code>building_train_2 / phoenix_6</code></td><td>9 / 85</td><td>0.02319</td><td>0.00718</td><td>0.00171</td><td><b>0.03208</b></td><td>0.07083</td><td><b>2.2× better</b></td></tr>
    <tr><td><code>building_train_8 / atlanta_1</code></td><td>3 / 30</td><td>0.00495</td><td>0.00114</td><td>0.00149</td><td><b>0.00758</b></td><td>0.03245</td><td><b>4.3× better</b></td></tr>
    <tr class="highlight"><td><b>Mean (8 Scenarios)</b></td><td><b>3–9 / 30–85</b></td><td><b>0.01725</b></td><td><b>0.00525</b></td><td><b>0.00576</b></td><td><b>0.02826</b></td><td><b>0.07631</b></td><td><b>2.70× (−63.0%)</b></td></tr>
  </tbody>
</table>

<h3>Key Ablation Insights &amp; Deployment Profile</h3>
<ul>
  <li><b>Coil-Delivery Cap transforms arctic heating:</b> Fixing airflow inversion cut Fairbanks regret by <b>62.5%</b> (0.19084 → 0.07150) and transferred zero-shot to the 85-zone <code>building_train_2/fairbanks_2</code> (0.03345 vs. 0.07981, 2.4× better).</li>
  <li><b>Mode-safe cooling eliminates desert hunting &amp; tropical droop:</b> Raw-error mode gating and φ<sub>cool</sub> ≤ 0.65 cut Phoenix by <b>37.5%</b> (0.07228 → 0.04515) and improved Singapore (0.03045 → 0.02738), outperforming <code>pid_water</code> across every climate.</li>
  <li><b>Official Kaggle Hidden-Gateway Validation:</b> On Kaggle's official 30-scenario hidden test gateway (offline CPU), upgrading OG-FIA v4 → <b>OG-FIA v6</b> cut Public LB regret by <b>−33.5%</b> (0.04359 → <b>0.02899</b>), closely matching our local 8-scenario zero-shot mean (0.02826) at &lt; 0.1 ms/step CPU latency (&lt; 0.8 s per 30-day episode).</li>
</ul>

<h2>4. Limitations &amp; Future Work</h2>
<p>
First, φ<sub>heat,cap</sub> = 0.26 is currently a fixed physical bound; online estimation of each AHU's exact coil saturation point from discharge vs. zone temperature telemetry could tighten arctic margins further. Second, in hot-humid tropical climates (Singapore), sensible-only dry-bulb economizer logic is conservative; incorporating enthalpy/humidity sensors when available could further reduce latent chiller load.
</p>

<h2>References</h2>
<ol class="refs">
  <li>Goldfeder et al., <i>NeurIPS 2026 Smart Buildings Competition</i>, Kaggle, 2026.</li>
  <li>Google, <i>Smart Buildings Simulator (<code>smart_control</code> / <code>sbsim</code>)</i>, Apache-2.0, 2026.</li>
  <li>ASHRAE, <i>Guideline 36-2021: High-Performance Sequences of Operation for HVAC Systems</i>, 2021.</li>
</ol>

</body>
</html>
"""
    html_path = OUT_DIR / "paper.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def main() -> None:
    fig1 = make_fig1()
    fig2 = make_fig2()
    html_path = build_html(fig1, fig2)
    pdf_path = OUT_DIR / "PAPER.pdf"
    cmd = [
        "google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated {fig1}, {fig2}, and {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

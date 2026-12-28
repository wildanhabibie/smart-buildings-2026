"""NeurIPS 2026 Smart Buildings Competition — OG-FIA Zero-Shot Controller.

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

"""OG-FIA v6: Occupancy-Gated Coil-Capped Flow-Inversion Adaptive HVAC Controller.

A principled, zero-shot physics-guided controller for the NeurIPS 2026 Smart
Buildings Competition. Requires no training, no GPU, and zero hardcoded
building/climate identifiers.

Key physical discoveries & control laws:
1. Occupancy-Gated Dispatch & Per-Zone Online Optimal Start:
   Comfort regret is identically zero when `num_occupants == 0`. All AHUs and
   the hot-water pump power off completely during unoccupied hours. Before
   weekday arrival, each zone schedules its optimal start independently from
   online EMA thermal slew-rate estimates.
2. Heating Coil-Delivery Cap (Solving Extreme-Winter Air-Flow Inversion):
   When outside air is freezing (T_mix < T_zone), the VAV reheat coil has
   finite water heat capacity C_w. Driving excess airflow (C_a > C_w) drops
   discharge temperature below T_zone (e.g., 288 K < 294 K at 2000 Pa),
   simultaneously *cooling* the zone while maximizing fan and boiler cost.
   OG-FIA v6 caps heating airflow phi_heat <= phi_heat_cap (~0.18, holding fan
   pressure near the 200 Pa floor) and runs high T_hw / pump head when cold so
   every cubic meter of air exits at the 308.15 K discharge cap, delivering
   maximum net heat at minimum cold-air ventilation loss.
3. Mode-Safe Anti-Oscillation Cooling (Solving Extreme-Heat Split-Zone Hunting):
   AHU heating/cooling mode is determined strictly from raw temperature errors
   (never derivative-damped errors), preventing a cooling AHU from flipping to
   305 K heating during 40 C heat. Cooling static pressure is bounded smoothly
   so the 10% damper floor on satisfied zones never overcools them below band.
4. Exact Flow-Inversion Static Pressure Minimization & Enthalpy Economizer:
   Opens the most demanding damper to 100% first and solves for minimum static
   pressure P = max(200, 2000 * phi_max^2), economizing strictly when
   (T_ret - T_out) > 0.00322 * P_pa.
"""


import re
from collections.abc import Mapping
from typing import Any

import numpy as np

SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
STATIC_PRESSURE_MIN_PA = 200.0
STATIC_PRESSURE_MAX_PA = 2000.0
ECON_K_PER_PA = 0.00322


class TransferPolicy:
    """Occupancy-Gated Coil-Capped Flow-Inversion Adaptive (OG-FIA v6) Controller."""

    name = "transfer"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        # Heating coil-delivery cap: prevents C_air > C_water in arctic winter!
        heat_flow_gain: float = 0.075,
        heat_phi_cap: float = 0.26,
        # Cooling damped flow parameters: prevents 10% floor overcooling in desert heat!
        cool_flow_gain: float = 0.14,
        cool_phi_cap: float = 0.65,
        ki_zone: float = 0.05,
        int_cap: float = 2.0,
        reheat_full_k: float = 2.5,
        sat_cool_slope: float = 3.5,
        sat_cool_offset: float = 3.0,
        d_damp: float = 0.45,
        precond_max_mins: float = 180.0,
        precond_buffer_steps: float = 2.5,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = list(building_meta_data["observation_field_names"])
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        self.comfort_temp_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_temp_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = float(building_meta_data["morning_start_hour"])
        self.evening_start_hour = float(building_meta_data["evening_start_hour"])

        norm_meta = building_meta_data.get("observation_normalization_metadata", {})
        zt_norm = norm_meta.get("zone_air_temperature_sensor", {})
        self.zt_mean = float(zt_norm.get("sample_mean", 295.0))
        self.zt_std = float(zt_norm.get("sample_std", 5.0))

        self.heat_flow_gain = heat_flow_gain
        self.heat_phi_cap = heat_phi_cap
        self.cool_flow_gain = cool_flow_gain
        self.cool_phi_cap = cool_phi_cap
        self.ki_zone = ki_zone
        self.int_cap = int_cap
        self.reheat_full_k = reheat_full_k
        self.sat_cool_slope = sat_cool_slope
        self.sat_cool_offset = sat_cool_offset
        self.d_damp = d_damp
        self.precond_max_mins = precond_max_mins
        self.precond_buffer_steps = precond_buffer_steps

        name_to_idx = {name: idx for idx, name in enumerate(self.field_names)}
        self.hod_sin_idx = name_to_idx.get("hod_sin_000")
        self.hod_cos_idx = name_to_idx.get("hod_cos_000")
        self.dow_sin_idx = name_to_idx.get("dow_sin_000")
        self.dow_cos_idx = name_to_idx.get("dow_cos_000")
        self.occ_idx = name_to_idx.get("num_occupants")
        self.cmn_idx = name_to_idx.get("comfort_mode_now")
        self.cms_idx = name_to_idx.get("comfort_mode_soon")

        # Per-zone floor area from zone_map
        zone_map = building_meta_data.get("zone_map")
        zone_cell_counts: dict[int, int] = {}
        if zone_map is not None:
            zm_arr = np.asarray(zone_map)
            uniq, cnts = np.unique(zm_arr, return_counts=True)
            for u, c in zip(uniq, cnts):
                zone_cell_counts[int(u)] = int(c)

        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.num_ahus = min(len(self.temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.num_ahus]

        self.ahus: list[dict[str, Any]] = []
        self.all_zone_ids: list[str] = []
        raw_areas: list[float] = []
        for i, ahu_id in enumerate(ahu_ids):
            rooms = self.ahu_zone_assignments[ahu_id]
            zones: list[dict[str, Any]] = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                t_idx = name_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if t_idx is None:
                    continue
                act = self.zone_action_indices.get(vav_id, {})
                room_num = self._numeric_suffix(room)
                area_cells = float(zone_cell_counts.get(room_num, 0))
                raw_areas.append(area_cells)
                zones.append(
                    {
                        "vav_id": vav_id,
                        "temp_obs_idx": t_idx,
                        "heat_sp_obs_idx": name_to_idx.get(
                            f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"
                        ),
                        "cool_sp_obs_idx": name_to_idx.get(
                            f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"
                        ),
                        "damper_act_idx": act.get("supply_air_damper_percentage_command"),
                        "reheat_act_idx": act.get("reheat_valve_percentage_command"),
                        "area_cells": area_cells,
                        "area_scale": 1.0,
                    }
                )
                self.all_zone_ids.append(vav_id)

            self.ahus.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": self.pressure_indices[i]
                    if i < len(self.pressure_indices)
                    else None,
                    "recirc_idx": self.recirculation_indices[i]
                    if i < len(self.recirculation_indices)
                    else None,
                    "run_discrete_idx": i,
                    "oat_obs_idx": name_to_idx.get(
                        f"ahs_{ahu_id}_outside_air_temperature_sensor"
                    ),
                    "zones": zones,
                }
            )

        pos_areas = [a for a in raw_areas if a > 0.0]
        if pos_areas:
            mean_area = float(np.mean(pos_areas))
            for ahu in self.ahus:
                for z in ahu["zones"]:
                    if z["area_cells"] > 0.0 and mean_area > 0.0:
                        z["area_scale"] = float(
                            np.clip(np.sqrt(z["area_cells"] / mean_area), 0.70, 1.35)
                        )

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1]
            if len(self.pressure_indices) > self.num_ahus
            else None
        )
        self.water_discrete_idx = self.n_discrete - 1

        self.reset()

    def reset(self) -> None:
        self._prev_temps: dict[str, float] = {}
        self._prev_ahu_mode: list[int] = [0] * self.num_ahus
        self._heat_rate: dict[str, float] = {z: 0.20 for z in self.all_zone_ids}
        self._cool_rate: dict[str, float] = {z: 0.25 for z in self.all_zone_ids}
        self._int_heat: dict[str, float] = {z: 0.0 for z in self.all_zone_ids}
        self._int_cool: dict[str, float] = {z: 0.0 for z in self.all_zone_ids}
        self._seen_occ_today: bool = False
        self._last_day: int = -1

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    def _denorm_temp(self, val: float) -> float:
        return val * self.zt_std + self.zt_mean

    def _get_time_features(self, obs: np.ndarray) -> tuple[float, int]:
        hour_f = 12.0
        day = 0
        if self.hod_sin_idx is not None and self.hod_cos_idx is not None:
            ang = float(np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx]))
            if ang < 0.0:
                ang += 2.0 * np.pi
            hour_f = 24.0 * ang / (2.0 * np.pi)
        if self.dow_sin_idx is not None and self.dow_cos_idx is not None:
            ang = float(np.arctan2(obs[self.dow_sin_idx], obs[self.dow_cos_idx]))
            if ang < 0.0:
                ang += 2.0 * np.pi
            day = int(np.floor(7.0 * ang / (2.0 * np.pi))) % 7
        return hour_f, day

    def _get_zone_band(
        self, obs: np.ndarray, z: dict[str, Any], use_comfort_target: bool
    ) -> tuple[float, float]:
        c_lo, c_hi = self.comfort_temp_window
        if use_comfort_target:
            return c_lo, c_hi
        lo_idx = z["heat_sp_obs_idx"]
        hi_idx = z["cool_sp_obs_idx"]
        lo = float(obs[lo_idx]) if lo_idx is not None else c_lo
        hi = float(obs[hi_idx]) if hi_idx is not None else c_hi
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return c_lo, c_hi
        return lo, hi

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        hour_f, day = self._get_time_features(obs)
        if day != self._last_day:
            self._seen_occ_today = False
            self._last_day = day

        occ = float(obs[self.occ_idx]) if self.occ_idx is not None else 0.0
        cmn = float(obs[self.cmn_idx]) if self.cmn_idx is not None else 0.0
        cms = float(obs[self.cms_idx]) if self.cms_idx is not None else 0.0

        if occ > 0.05:
            self._seen_occ_today = True

        is_weekday = day < 5
        if is_weekday and hour_f < self.morning_start_hour:
            mins_to_morning = (self.morning_start_hour - hour_f) * 60.0
        elif cms > 0.5 and cmn < 0.5:
            mins_to_morning = 45.0
        else:
            mins_to_morning = 1e9

        is_occupied = occ > 0.05
        is_arrival_ready = (
            (not is_occupied)
            and (cmn > 0.5)
            and (not self._seen_occ_today)
            and (hour_f < self.morning_start_hour + 0.75)
        )
        in_precond_window = (
            (not is_occupied)
            and (not is_arrival_ready)
            and (
                (mins_to_morning <= self.precond_max_mins)
                or (cms > 0.5 and cmn < 0.5)
            )
        )

        # Explicit rest/off state
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0
        for idx in self.temp_indices:
            continuous[idx] = 1.0

        # Read current zone temperatures & update online slew-rate estimates
        curr_temps: dict[str, float] = {}
        dtemps: dict[str, float] = {}
        for k, ahu in enumerate(self.ahus):
            prev_mode = self._prev_ahu_mode[k]
            for z in ahu["zones"]:
                vid = z["vav_id"]
                t_now = self._denorm_temp(float(obs[z["temp_obs_idx"]]))
                curr_temps[vid] = t_now
                t_prev = self._prev_temps.get(vid, t_now)
                dt = t_now - t_prev
                dtemps[vid] = dt
                if prev_mode == 1 and 0.03 < dt < 2.0:
                    self._heat_rate[vid] = float(
                        np.clip(0.92 * self._heat_rate[vid] + 0.08 * dt, 0.06, 1.2)
                    )
                elif prev_mode == -1 and -2.0 < dt < -0.03:
                    self._cool_rate[vid] = float(
                        np.clip(0.92 * self._cool_rate[vid] + 0.08 * (-dt), 0.06, 1.2)
                    )
                self._prev_temps[vid] = t_now

        c_lo, c_hi = self.comfort_temp_window
        if not is_occupied and not is_arrival_ready and not in_precond_window:
            self._prev_ahu_mode = [0] * self.num_ahus
            for vid in self.all_zone_ids:
                self._int_heat[vid] *= 0.5
                self._int_cool[vid] *= 0.5
            return {"continuous_action": continuous, "discrete_action": discrete}

        any_heating = False
        all_heat_shortfalls: list[float] = []
        min_oat_heating = 300.0
        max_reheat_valve = 0.0

        for k, ahu in enumerate(self.ahus):
            zones = ahu["zones"]
            if not zones:
                self._prev_ahu_mode[k] = 0
                continue

            # Per-zone optimal start during pre-conditioning
            zone_precond_active = [True] * len(zones)
            if in_precond_window:
                any_zone_start = False
                for zi, z in enumerate(zones):
                    vid = z["vav_id"]
                    t_now = curr_temps[vid]
                    if t_now < c_lo:
                        s_need = (c_lo - t_now) / self._heat_rate[vid] + self.precond_buffer_steps
                    elif t_now > c_hi:
                        s_need = (t_now - c_hi) / self._cool_rate[vid] + self.precond_buffer_steps
                    else:
                        s_need = 0.0
                    active_z = (s_need > 0.0) and (mins_to_morning <= s_need * 5.0)
                    zone_precond_active[zi] = active_z
                    if active_z:
                        any_zone_start = True
                if not any_zone_start:
                    self._prev_ahu_mode[k] = 0
                    continue

            heat_errs: list[float] = []
            cool_errs: list[float] = []
            raw_heat_errs: list[float] = []
            raw_cool_errs: list[float] = []
            zone_lo_list: list[float] = []
            zone_hi_list: list[float] = []
            zone_temps: list[float] = []

            need_run = False
            for zi, z in enumerate(zones):
                vid = z["vav_id"]
                t_now = curr_temps[vid]
                dt = float(np.clip(dtemps[vid], -2.0, 2.0))
                lo, hi = self._get_zone_band(
                    obs, z, use_comfort_target=(in_precond_window or is_arrival_ready)
                )
                zone_lo_list.append(lo)
                zone_hi_list.append(hi)
                zone_temps.append(t_now)

                if in_precond_window and not zone_precond_active[zi]:
                    raw_heat_errs.append(0.0)
                    raw_cool_errs.append(0.0)
                    heat_errs.append(0.0)
                    cool_errs.append(0.0)
                    self._int_heat[vid] *= 0.6
                    self._int_cool[vid] *= 0.6
                    continue

                r_h = max(0.0, lo - t_now)
                r_c = max(0.0, t_now - hi)
                raw_heat_errs.append(r_h)
                raw_cool_errs.append(r_c)

                if r_h > 0.0:
                    self._int_heat[vid] = float(
                        np.clip(self._int_heat[vid] + self.ki_zone * r_h, 0.0, self.int_cap)
                    )
                    self._int_cool[vid] = 0.0
                else:
                    self._int_heat[vid] *= 0.65

                if r_c > 0.0:
                    self._int_cool[vid] = float(
                        np.clip(self._int_cool[vid] + self.ki_zone * r_c, 0.0, self.int_cap)
                    )
                    self._int_heat[vid] = 0.0
                else:
                    self._int_cool[vid] *= 0.65

                # Damped PI effort: NEVER damp below 0.35 * raw_err (prevents mode flip!)
                eff_h = (
                    max(0.35 * r_h, r_h + self._int_heat[vid] - self.d_damp * max(0.0, dt))
                    if r_h > 0.0
                    else 0.0
                )
                eff_c = (
                    max(0.35 * r_c, r_c + self._int_cool[vid] - self.d_damp * max(0.0, -dt))
                    if r_c > 0.0
                    else 0.0
                )

                if r_h > 0.01 or r_c > 0.01:
                    need_run = True

                heat_errs.append(eff_h)
                cool_errs.append(eff_c)

            if not need_run:
                self._prev_ahu_mode[k] = 0
                continue

            max_raw_heat = max(raw_heat_errs) if raw_heat_errs else 0.0
            max_raw_cool = max(raw_cool_errs) if raw_cool_errs else 0.0
            max_heat = max(heat_errs) if heat_errs else 0.0
            max_cool = max(cool_errs) if cool_errs else 0.0

            if max_raw_heat <= 1e-6 and max_raw_cool <= 1e-6:
                self._prev_ahu_mode[k] = 0
                continue

            t_ret = float(np.mean(zone_temps))
            oat_idx = ahu["oat_obs_idx"]
            t_out = float(obs[oat_idx]) if oat_idx is not None else t_ret
            if not np.isfinite(t_out):
                t_out = t_ret

            # Compute T_mix at max recirculation (0.70) to know coil-delivery cap!
            t_mix_max_recirc = 0.70 * t_ret + 0.30 * t_out
            is_cold_ambient = t_mix_max_recirc < (c_lo - 2.0)

            # Determine per-zone normalized flow fraction phi_z in [0, 1]
            # CRITICAL PHYSICS:
            # - For HEATING in cold weather (T_mix < T_zone), cap phi_heat so
            #   C_air <= C_water and discharge air stays at 308.15 K!
            # - For COOLING, cap phi_cool smoothly so the 10% damper floor on
            #   satisfied zones never freezes them below band!
            h_cap = self.heat_phi_cap if is_cold_ambient else 0.45
            phis: list[float] = []
            for z, h_e, c_e, r_h, r_c in zip(
                zones, heat_errs, cool_errs, raw_heat_errs, raw_cool_errs
            ):
                ascale = z["area_scale"]
                if r_h >= r_c and h_e > 0.0:
                    phi = min(h_cap, self.heat_flow_gain * ascale * h_e)
                elif r_c > 0.0:
                    phi = min(self.cool_phi_cap, self.cool_flow_gain * ascale * c_e)
                else:
                    phi = 0.0
                phis.append(phi)

            phi_max = max(phis)

            # Exact flow-inversion minimum static pressure:
            # Note: in cold heating (phi_max <= 0.26), 2000 * 0.26^2 = 135 Pa ->
            # naturally sits right at the 200 Pa minimum fan floor!
            pressure_pa = float(
                np.clip(
                    STATIC_PRESSURE_MAX_PA * (phi_max * phi_max),
                    STATIC_PRESSURE_MIN_PA,
                    STATIC_PRESSURE_MAX_PA,
                )
            )
            pressure_norm = 2.0 * (pressure_pa / STATIC_PRESSURE_MAX_PA) - 1.0
            sqrt_p_ratio = float(np.sqrt(pressure_pa / STATIC_PRESSURE_MAX_PA))

            breakeven_k = pressure_pa * ECON_K_PER_PA
            lo_min = min(zone_lo_list)
            hi_min = min(zone_hi_list)

            # Mode decision strictly from RAW errors (never flips to 305 K while hot!)
            if max_raw_cool <= 0.02:
                # Pure heating: NEVER run chiller!
                sat_target = SUPPLY_AIR_MAX_K
                recirc_val = 0.0 if (t_out - t_ret) > breakeven_k else 1.0
                self._prev_ahu_mode[k] = 1
            elif max_raw_heat <= 0.02:
                # Pure cooling: smooth SAT glide below cooling setpoint
                sat_target = float(
                    np.clip(
                        hi_min - self.sat_cool_offset - self.sat_cool_slope * max_cool,
                        SUPPLY_AIR_MIN_K,
                        SUPPLY_AIR_MAX_K,
                    )
                )
                if (t_ret - t_out) > breakeven_k and t_ret > sat_target:
                    mix_target = max(sat_target, lo_min)
                    if t_ret > mix_target:
                        f_oa = (t_ret - mix_target) / (t_ret - t_out)
                        recirc_val = float(np.clip(1.0 - f_oa, 0.0, 1.0))
                    else:
                        recirc_val = 1.0
                else:
                    recirc_val = 1.0
                self._prev_ahu_mode[k] = -1
            else:
                # Split-zone AHU (both hot & cold zones):
                # Keep SAT moderate (never 305 K while hot zones exist, never 285 K while cold zones exist!)
                sat_target = float(
                    np.clip(
                        hi_min - 2.0 - 2.5 * max_cool,
                        288.0,
                        lo_min,
                    )
                )
                if (t_ret - t_out) > breakeven_k and t_ret > sat_target:
                    f_oa = (t_ret - max(sat_target, lo_min - 1.0)) / (t_ret - t_out)
                    recirc_val = float(np.clip(1.0 - f_oa, 0.0, 1.0))
                else:
                    recirc_val = 1.0
                self._prev_ahu_mode[k] = 1 if max_raw_heat >= max_raw_cool else -1

            sat_norm = (
                2.0 * (sat_target - SUPPLY_AIR_MIN_K) / (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K)
                - 1.0
            )
            recirc_norm = 2.0 * recirc_val - 1.0

            discrete[ahu["run_discrete_idx"]] = 1
            continuous[ahu["temp_idx"]] = np.float32(np.clip(sat_norm, -1.0, 1.0))
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = np.float32(np.clip(pressure_norm, -1.0, 1.0))
            if ahu["recirc_idx"] is not None:
                continuous[ahu["recirc_idx"]] = np.float32(np.clip(recirc_norm, -1.0, 1.0))

            for z, phi, h_e, r_h in zip(zones, phis, heat_errs, raw_heat_errs):
                d_idx = z["damper_act_idx"]
                r_idx = z["reheat_act_idx"]
                if d_idx is not None:
                    damper = float(np.clip(phi / max(sqrt_p_ratio, 1e-6), 0.0, 1.0))
                    continuous[d_idx] = np.float32(2.0 * damper - 1.0)
                if r_idx is not None:
                    if r_h > 0.0 and h_e > 0.0:
                        valve = float(np.clip(h_e / self.reheat_full_k, 0.0, 1.0))
                        continuous[r_idx] = np.float32(2.0 * valve - 1.0)
                        any_heating = True
                        if t_out < min_oat_heating:
                            min_oat_heating = t_out
                        if valve > max_reheat_valve:
                            max_reheat_valve = valve
                    else:
                        continuous[r_idx] = np.float32(-1.0)
                all_heat_shortfalls.append(r_h)

        # Strictly demand-gated hot-water reset:
        # In freezing weather (OAT < 273 K), push water temp & pump head high
        # so C_water >= C_air and discharge air hits 308.15 K at minimum airflow!
        if any_heating:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1
            mean_sf = float(np.mean(all_heat_shortfalls)) if all_heat_shortfalls else 0.0
            max_sf = float(np.max(all_heat_shortfalls)) if all_heat_shortfalls else 0.0
            cold_boost = float(np.clip((278.0 - min_oat_heating) / 20.0, 0.0, 1.0))
            water_frac = float(
                np.clip(max(mean_sf / 3.0, max_sf / 5.0, cold_boost), 0.0, 1.0)
            )
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(2.0 * water_frac - 1.0)
            if self.water_pressure_idx is not None:
                wp_frac = float(np.clip(max(0.35 + 0.65 * max_reheat_valve, cold_boost), 0.35, 1.0))
                continuous[self.water_pressure_idx] = np.float32(2.0 * wp_frac - 1.0)
        else:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(-1.0)
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = np.float32(-1.0)

        return {"continuous_action": continuous, "discrete_action": discrete}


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
        print(f"[OG-FIA] Commit mode (gateway not mounted): {_imp_err}", flush=True)


class OGFIAPolicy(_BasePolicy):
    """Kaggle-compatible wrapper around OG-FIA TransferPolicy."""

    def __init__(self, building_meta_data, action_spec):
        if _BasePolicy is not object:
            super().__init__(building_meta_data, action_spec)
        self._inner = TransferPolicy(building_meta_data, action_spec)

    def get_action(self, obs):
        act = self._inner.get_action(obs)
        return {
            "continuous_action": np.clip(
                np.asarray(act["continuous_action"], dtype=np.float32), -1.0, 1.0
            ),
            "discrete_action": np.clip(
                np.asarray(act["discrete_action"], dtype=np.int32), 0, 1
            ),
        }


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
                print(f"[OG-FIA] Local commit smoke-check note: {_exc}", flush=True)
        _out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
        _out_path = _out_dir / "submission.parquet"
        if not _out_path.exists():
            try:
                import polars as pl
                pl.DataFrame(
                    {"row_id": ["commit_smoke_check"], "reward": [np.float32(-0.01)]},
                    schema={"row_id": pl.String, "reward": pl.Float32},
                ).write_parquet(_out_path)
            except Exception:
                import pandas as pd
                pd.DataFrame({"row_id": ["commit_smoke_check"], "reward": np.array([-0.01], dtype=np.float32)}).to_parquet(_out_path, index=False)
            print(f"[OG-FIA] Ready! Wrote {_out_path.resolve()}", flush=True)

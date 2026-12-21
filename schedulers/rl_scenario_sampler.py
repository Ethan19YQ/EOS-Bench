# -*- coding: utf-8 -*-
"""
rl_scenario_sampler.py

Main functionality:
This module builds temporary training scenarios for reinforcement learning by
randomly sampling satellites, missions, planning horizons, capacity modes, and
agility profiles from an existing scenario JSON file. It also clips observation
and communication windows to the sampled time range and writes the sampled
scenario to a temporary JSON file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import random
import re
from datetime import datetime, timedelta, timezone


# -------------------------
# helpers
# -------------------------


def _parse_iso(s: str) -> datetime:
    # Keep consistent with scenario_loader._parse_iso_time
    # while avoiding circular dependency here
    s = (s or "").strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _format_iso(dt: datetime) -> str:
    # Output a unified +00:00 string for simplicity
    # Note: the loader strips tzinfo consistently, so it does not matter
    # whether tzinfo is present here
    return dt.replace(microsecond=0).isoformat() + "+00:00"


def _slice_angle_data(data: Any, start_idx: int, end_idx: int) -> Any:
    """Robust slicing for agile_data and non_agile_data.

    Supports:
    - list: direct slicing
    - dict: apply the same slice to list values in the dict, while preserving others
    - other types: return as is
    """
    if data is None:
        return None
    if isinstance(data, list):
        return data[start_idx:end_idx]
    if isinstance(data, dict):
        out = {}
        for k, v in data.items():
            if isinstance(v, list):
                out[k] = v[start_idx:end_idx]
            else:
                out[k] = v
        return out
    return data


def parse_scale_from_name(stem: str) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    """Parse (Sats, M, T_days) from the scenario filename stem.
    Return None if parsing fails.
    """
    m1 = re.search(r"Sats(\d+)", stem)
    m2 = re.search(r"_M(\d+)", stem)
    m3 = re.search(r"_T([0-9.]+)d", stem)
    sats = int(m1.group(1)) if m1 else None
    tasks = int(m2.group(1)) if m2 else None
    tdays = float(m3.group(1)) if m3 else None
    return sats, tasks, tdays


CAPACITY_MODES = [
    "Low-Capacity",
    "Standard-Capacity",
    "High-Capacity",
    "Mixed-Capacity A",
    "Mixed-Capacity B",
    "Mixed-Capacity C",
]

AGILITY_PROFILES = [
    "High-Agility",
    "Standard-Agility",
    "Low-Agility",
    "Limited-Agility",
]


def _apply_capacity_mode_to_satellites(sats: List[dict], mode: str, rng: random.Random) -> None:
    """Use the splitter's capacity factors and undo any previous scaling."""
    from input.scenario_splitter import get_capacity_scales
    scales = get_capacity_scales(len(sats), mode, rng.randrange(2**31))
    for sat, factor in zip(sats, scales):
        extra = sat.setdefault("extra", {})
        previous = float(extra.get("capacity_scale", 1.0))
        if previous <= 0:
            raise ValueError("Invalid source capacity_scale")
        specs = sat.setdefault("satellite_specs", {})
        for field in ("max_data_storage_GB", "max_power_W"):
            if field in specs:
                specs[field] = float(specs[field]) * factor / previous
        extra["capacity_scale"] = factor
    # Standard group remains unchanged


@dataclass
class SampledScenarioInfo:
    base_json: Path
    tmp_json: Path
    sampled_sats: int
    sampled_tasks: int
    sampled_days: float
    capacity_mode: str
    agility_profile: str


def build_temp_training_scenario(
    base_json: Path,
    *,
    out_dir: Path,
    rng: random.Random,
) -> SampledScenarioInfo:
    """Generate a temporary training scenario file from base_json and return its metadata."""
    raw = json.loads(Path(base_json).read_text(encoding="utf-8"))

    meta = raw.setdefault("metadata", {})

    # Fallback: if parsing fails, use actual counts
    sats_list = raw.get("satellites") or raw.get("satellite") or []
    missions_list = raw.get("missions") or raw.get("tasks") or []
    if not sats_list or not missions_list:
        raise ValueError(f"Empty training instance: {base_json}")
    st = _parse_iso(meta.get("creation_time") or raw.get("start_time") or raw.get("scenario_start_time"))
    if "duration" in meta:
        seconds = float(meta["duration"])
    else:
        seconds = (_parse_iso(raw.get("end_time") or raw.get("scenario_end_time")) - st).total_seconds()
    if seconds <= 0:
        raise ValueError(f"Invalid training horizon: {base_json}")
    sampled_sats = rng.randint(1, len(sats_list))
    sampled_tasks = rng.randint(1, len(missions_list))
    sampled_days = min(seconds / 86400, rng.randint(1, max(1, int(seconds // 43200))) * .5)

    # Randomly select capacity mode and agility profile

    # Randomly select capacity mode and agility profile
    capacity_mode = rng.choice(CAPACITY_MODES)
    agility_profile = rng.choice(AGILITY_PROFILES)

    # Select satellites
    sat_ids = [s.get("id") for s in sats_list if isinstance(s, dict) and s.get("id") is not None]
    sat_ids = [str(x) for x in sat_ids]
    rng.shuffle(sat_ids)
    keep_sat_ids = set(sat_ids[:sampled_sats])
    sats_new = [s for s in sats_list if isinstance(s, dict) and str(s.get("id")) in keep_sat_ids]

    # Select missions
    mission_ids = [m.get("id") for m in missions_list if isinstance(m, dict) and m.get("id") is not None]
    mission_ids = [str(x) for x in mission_ids]
    rng.shuffle(mission_ids)
    keep_mission_ids = set(mission_ids[:sampled_tasks])
    missions_new = [m for m in missions_list if isinstance(m, dict) and str(m.get("id")) in keep_mission_ids]

    et = st + timedelta(days=sampled_days)
    meta.update(creation_time=_format_iso(st), duration=(et-st).total_seconds())
    for field in ("end_time", "scenario_end_time"):
        if field in raw:
            raw[field] = _format_iso(et)
    meta.setdefault("extra", {}).update(capacity_pattern=capacity_mode, agility_profile=agility_profile)
    durations = {str(m["id"]): float((m.get("observation_requirement") or {}).get("duration_s", 0.))
                 for m in missions_new}

    def trimmed(rows, observation):
        for row in rows:
            if str(row["satellite_id"]) not in keep_sat_ids:
                continue
            mid = str(row.get("mission_id"))
            if observation and mid not in keep_mission_ids:
                continue
            kept = []
            for w in row.get("time_windows", [row]):
                ws, we = _parse_iso(w["start_time"]), _parse_iso(w["end_time"])
                a, b = max(ws, st), min(we, et)
                if a >= b or (observation and (b-a).total_seconds() < durations[mid]):
                    continue
                if (a, b) != (ws, we):
                    step = float(w.get("time_step") or row.get("time_step") or meta.get("time_step") or 1)
                    lo = round((a-ws).total_seconds() / step)
                    hi = round((b-ws).total_seconds() / step)
                    w = dict(w, start_time=_format_iso(a), end_time=_format_iso(b))
                    for key in ("agile_data", "non_agile_data"):
                        data = w.get(key, row.get(key))
                        if data is not None:
                            w[key] = _slice_angle_data(data, lo, hi)
                kept.append(w)
            if kept:
                yield dict(row, time_windows=kept)

    obs_new = list(trimmed(raw.get("observation_windows") or [], True))
    comm_new = list(trimmed(raw.get("communication_windows") or [], False))

    # Write back

    # Write back
    raw["satellites"] = sats_new
    raw["missions"] = missions_new
    raw["observation_windows"] = obs_new
    if "communication_windows" in raw:
        raw["communication_windows"] = comm_new

    # Apply capacity mode
    _apply_capacity_mode_to_satellites(raw["satellites"], capacity_mode, rng)

    # Record sampling metadata for easier troubleshooting in training logs
    meta["rl_sampling"] = {
        "base_json": str(Path(base_json).name),
        "sampled_sats": sampled_sats,
        "sampled_tasks": sampled_tasks,
        "sampled_days": sampled_days,
        "capacity_mode": capacity_mode,
        "agility_profile": agility_profile,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    from uuid import uuid4
    tmp_path = out_dir / f"tmp_rl_{uuid4().hex}.json"
    tmp_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    return SampledScenarioInfo(
        base_json=Path(base_json).resolve(),
        tmp_json=tmp_path.resolve(),
        sampled_sats=sampled_sats,
        sampled_tasks=sampled_tasks,
        sampled_days=sampled_days,
        capacity_mode=capacity_mode,
        agility_profile=agility_profile,
    )

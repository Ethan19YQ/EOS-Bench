# -*- coding: utf-8 -*-
"""
main.py

Main functionality:
This script manages batch benchmarking and evaluation for satellite scheduling.
It supports MIP, heuristic methods, meta-heuristic methods, and PPO-based
reinforcement learning workflows, including optional training, testing,
parallel execution, result export, and batch run logging.

Description
----
- class_id=1: MIP (Mixed Integer Programming)
- class_id=2: Heuristic (completion/profit/balance/timeliness)
- class_id=3: Meta-heuristics (sa/ga/aco/alns)
- class_id=4: PPO (Reinforcement Learning, divided into Train and Test phases)
"""

from __future__ import annotations

import os
import sys
import argparse
import time
import re
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple, Any, Optional

from schedulers.scenario_loader import load_scheduling_problem_from_json
from schedulers.constraint_model import ConstraintModel, Schedule
from schedulers.engine import SchedulingEngine
from schedulers.schedule_output import save_schedule_to_json, plot_schedule_gantt
from schedulers.evaluation_metrics import compute_evaluation_metrics, EvaluationMetrics

from algorithms.objectives import ObjectiveWeights
from algorithms.factory import create_algorithm
from schedulers.weather_mask import resolve_weather_config

BASE_DIR = Path(__file__).resolve().parent
SCENARIO_DIR = BASE_DIR / "output"
SCHEDULE_DIR = BASE_DIR / "output" / "schedules"
MODELS_DIR = BASE_DIR / "output" / "models"


def _get_torch_device_prefer_cuda() -> str:
    """Try to return an available device string without strictly depending on torch."""
    try:
        import torch  # type: ignore
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _objective_desc(w: ObjectiveWeights | None, algo_name: str, class_id: int) -> str:
    """Format the optimization objective into a readable string for logging."""
    if class_id in (1, 3, 4) and w is not None:
        return (
            f"profit={w.w_profit:g},completion={w.w_completion:g},"
            f"timeliness={w.w_timeliness:g},balance={w.w_balance:g}"
        )
    if class_id == 2:
        return f"implicit({algo_name})"
    return "N/A"


def _parse_weights_from_model_name(name: str) -> ObjectiveWeights | None:
    """Parse objective weights from the model filename, for example _p1_c0_t0_b0."""
    m = re.search(r"_p([0-9.]+)_c([0-9.]+)_t([0-9.]+)_b([0-9.]+)", name)
    if not m:
        return None
    try:
        return ObjectiveWeights(float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
    except Exception:
        return None


def _sat_count_from_scenario_name(scenario_name: str) -> int | None:
    """Parse the number of satellites from the scenario filename. Return None if parsing fails."""
    m = re.search(r"Sats(\d+)", scenario_name)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _stable_seed(text: str) -> int:
    """Generate a stable 31-bit seed that remains constant for the same text."""
    try:
        digest = hashlib.md5(text.encode("utf-8"), usedforsecurity=False)
    except TypeError:  # Python 3.8: identical digest without the newer keyword.
        digest = hashlib.md5(text.encode("utf-8"))
    h = digest.hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def _list_scenario_jsons(output_dir: Path) -> list[Path]:
    """Recursively scan all scenario JSON files under output_dir, skipping the schedules directory."""
    candidates: list[Path] = []
    for p in output_dir.rglob("Scenario_*.json"):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(output_dir)
        except Exception:
            rel = p
        if "schedules" in rel.parts or "train_instances" in rel.parts:
            continue
        candidates.append(p)

    uniq = sorted({c.resolve() for c in candidates}, key=lambda x: str(x))
    return [Path(p) for p in uniq]


def _runlog_columns() -> list[tuple[str, str, str, int]]:
    return [
        ("Scenario", "scenario_name", "<", 26),
        ("Algo", "algo_name", "<", 16),
        ("Class", "class_id", ">", 5),
        ("Objective", "objective", "<", 44),
        ("TP", "TP", ">", 12),
        ("TCR", "TCR", ">", 12),
        ("BD", "BD", ">", 12),
        ("TM", "TM", ">", 12),
        ("RT(s)", "RT", ">", 12),
        ("Gap", "GAP", ">", 10),
        ("Plan", "plan", "<", 42),
        ("Note", "note", "<", 60),
    ]


def _fmt_cell(val: object, width: int, key: str = "") -> str:
    if val is None:
        s = ""
    else:
        if key == "class_id":
            try:
                s = str(int(val))
            except Exception:
                s = str(val)
        elif isinstance(val, bool):
            s = str(val)
        elif isinstance(val, int):
            s = str(val)
        elif isinstance(val, float):
            s = f"{val:.3f}"
        else:
            s = str(val)

    if len(s) > width:
        if width <= 3:
            s = s[:width]
        else:
            s = s[: width - 3] + "..."
    return s


def _format_row(row: dict) -> str:
    cols = _runlog_columns()
    parts: list[str] = []
    for _, key, align, width in cols:
        cell = _fmt_cell(row.get(key, ""), width, key)
        parts.append(f" {cell:{align}{width}} ")
    return "|" + "|".join(parts) + "|"


def _format_header_line() -> tuple[str, str]:
    cols = _runlog_columns()
    header_cells = [f" {name:{align}{width}} " for (name, _, align, width) in cols]
    header = "|" + "|".join(header_cells) + "|"
    sep = "+" + "+".join(["-" * (width + 2) for (_, _, _, width) in cols]) + "+"
    return header, sep


def _append_runlog_row(log_path: Path, row: dict) -> None:
    scenario_file = str(row.get("scenario_file", ""))
    line = _format_row(row)
    if scenario_file:
        line = f"{line}  scenario_json={scenario_file}"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


def _train_one_process(
        run_id: int,
        device: str,
        model_path: Path,
        episodes: int,
        rollout_steps: int,
        max_actions: int,
        placement_mode: str,
        downlink_ratio: float,
        unassigned_penalty: float,
        objective_weights: ObjectiveWeights,
        reward_scale: float,
        seed: int,
        non_agile_transition_s: float,
        resample_every_episodes: int,
        save_every_episodes: int,
        resume_if_exists: bool,
        cuda_visible_devices: Optional[str] = None,
        training_weather_config: dict | None = None,
) -> str:
    """Single RL training run in one process to avoid GPU pickle issues."""
    if cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    dev = device
    if device.startswith("cuda") and ":" not in device:
        dev = "cuda:0"

    from algorithms.ppo.learning import PPOLearningScheduler, PPORunConfig

    cfg = PPORunConfig(
        episodes=int(episodes),
        resample_every_episodes=int(resample_every_episodes),
        save_every_episodes=int(save_every_episodes),
        resume_if_exists=bool(resume_if_exists),
        rollout_steps=int(rollout_steps),
        max_actions=int(max_actions),
        placement_mode=str(placement_mode),
        unassigned_penalty=float(unassigned_penalty),
        downlink_duration_ratio=float(downlink_ratio),
        device=str(dev),
        seed=int(seed),
        objective_weights=objective_weights,
        reward_scale=float(reward_scale),
        non_agile_transition_s=float(non_agile_transition_s),
        training_weather_config=training_weather_config,
    )

    learner = PPOLearningScheduler(model_path=str(model_path), run_cfg=cfg)
    mpth = learner.train(BASE_DIR)
    return str(mpth)

def run_single_scheduling(
        problem_json: Path,
        class_id: int,
        algo_name: str,
        placement_mode: str = "earliest",
        unassigned_penalty: float = 1000.0,
        downlink_duration_ratio: float = 1.0,
        agility_profile: str = "Standard-Agility",
        non_agile_transition_s: float = 10.0,
        objective_weights: ObjectiveWeights = ObjectiveWeights(1.0, 0.0, 0.0, 0.0),
        cfg_overrides: dict | None = None,
        schedule_dir: Path | None = None,
        rl_model_path: str = "",
        rl_device: str = "cpu",
        rl_max_actions: int = 256,
        rl_unassigned_penalty: float = 1.0,
        weather_config: dict | None = None,
) -> Tuple[EvaluationMetrics, Path, Path]:
    """Single evaluation run plus output result files including JSON, Gantt chart, and metrics."""

    problem = load_scheduling_problem_from_json(problem_json, weather_config=weather_config)

    cm = ConstraintModel(
        problem=problem,
        placement_mode=placement_mode,
        unassigned_penalty=unassigned_penalty,
        downlink_duration_ratio=downlink_duration_ratio,
        agility_profile=agility_profile,
        non_agile_transition_s=non_agile_transition_s,
    )

    algo_name_norm = (algo_name or "").lower().strip()

    if class_id in (1, 2, 3):
        cfg_overrides = dict(cfg_overrides or {})
        cfg_overrides.setdefault("agility_profile", agility_profile)
        cfg_overrides.setdefault("non_agile_transition_s", non_agile_transition_s)

        algorithm = create_algorithm(
            algo_name=algo_name_norm,
            objective_weights=objective_weights,
            cfg_overrides=cfg_overrides or {},
        )
        engine = SchedulingEngine(problem=problem, constraint_model=cm, algorithm=algorithm)
        t0 = time.time()
        best_schedule: Schedule = engine.run()
        t1 = time.time()

    elif class_id == 4:
        if algo_name_norm not in ("ppo",):
            raise ValueError("class_id=4 only supports algo_name='ppo'")
        from algorithms.ppo.learning import PPOLearningScheduler, PPORunConfig

        rl_algo = PPOLearningScheduler(
            model_path=rl_model_path if rl_model_path else None,
            run_cfg=PPORunConfig(
                max_actions=rl_max_actions,
                placement_mode=placement_mode,
                unassigned_penalty=rl_unassigned_penalty,
                downlink_duration_ratio=downlink_duration_ratio,
                device=rl_device,
                objective_weights=objective_weights,
                agility_profile=agility_profile,
                non_agile_transition_s=non_agile_transition_s,
            ),
        )
        t0 = time.time()
        best_schedule = rl_algo.search(
            problem=problem,
            constraint_model=cm,
            initial_schedule=cm.build_initial_schedule(),
            base_dir=BASE_DIR,
        )
        t1 = time.time()

    else:
        raise ValueError("class_id must be between 1 and 4")

    runtime = t1 - t0

    metrics = compute_evaluation_metrics(
        problem=problem,
        schedule=best_schedule,
        runtime_seconds=runtime,
        robustness_tp_samples=None,
        mip_gap=(best_schedule.metadata.get("mip_gap") if hasattr(best_schedule, "metadata") else None),
    )

    schedule_dir = schedule_dir or SCHEDULE_DIR
    schedule_dir.mkdir(parents=True, exist_ok=True)

    if class_id in (1, 3):
        ow = objective_weights
        obj_tag = f"p{ow.w_profit:g}_c{ow.w_completion:g}_t{ow.w_timeliness:g}_b{ow.w_balance:g}"
        output_basename = f"scheduler_{problem_json.stem}_c{class_id}_{algo_name_norm}_{obj_tag}"
    elif class_id == 4:
        model_tag = Path(rl_model_path).stem if rl_model_path else "unknown"
        output_basename = f"scheduler_{problem_json.stem}_c{class_id}_{algo_name_norm}_{model_tag}"
    else:
        obj_tag = "implicit"
        output_basename = f"scheduler_{problem_json.stem}_c{class_id}_{algo_name_norm}_{obj_tag}"

    if problem.weather_metadata:
        output_basename += "_wm" + problem.weather_metadata["mask_sha256"][:12]
    schedule_json_path = schedule_dir / f"{output_basename}.json"
    gantt_png_path = schedule_dir / f"{output_basename}.png"

    save_schedule_to_json(best_schedule, problem, schedule_json_path, metrics)
    plot_schedule_gantt(best_schedule, problem, gantt_png_path, metrics)

    gap_str = "" if metrics.mip_gap is None else f" GAP={metrics.mip_gap:.6g}"
    print(
        f"[INFO] algo={algo_name_norm} class={class_id} "
        f"RT={runtime:.3f}s TP={metrics.task_profit:.3f} "
        f"TCR={metrics.task_completion_rate:.3f} "
        f"BD={metrics.balance_degree:.3f} TM={metrics.timeliness_metric:.3f}{gap_str}"
    )
    print(f"[INFO] saved: {schedule_json_path.name}")

    return metrics, schedule_json_path, gantt_png_path


def _worker_run_single(job: dict[str, Any]) -> dict[str, Any]:
    """Subprocess worker function that runs one algorithm instance and returns a log row dictionary."""
    scenario_json = Path(job["scenario_json"])
    scenario_name = job["scenario_name"]
    scenario_file = job["scenario_file"]
    class_id = int(job["class_id"])
    algo_name = str(job["algo_name"])
    placement_mode = str(job["placement_mode"])
    downlink_duration_ratio = float(job["downlink_duration_ratio"])
    unassigned_penalty = float(job["unassigned_penalty"])
    agility_profile = str(job.get("agility_profile", "Standard-Agility"))
    non_agile_transition_s = float(job.get("non_agile_transition_s", 10.0))
    cfg_overrides = dict(job.get("cfg_overrides", {}) or {})
    schedule_dir = Path(job.get("schedule_dir", str(SCHEDULE_DIR)))

    # RL configuration
    rl_model_path = str(job.get("rl_model_path", ""))
    rl_device = str(job.get("rl_device", "cpu"))
    rl_max_actions = int(job.get("rl_max_actions", 256))

    ow = job.get("objective_weights")
    if isinstance(ow, ObjectiveWeights):
        objective_weights = ow
    else:
        objective_weights = ObjectiveWeights(*ow)

    if class_id in (1, 3, 4):
        objective_desc = _objective_desc(objective_weights, algo_name, class_id)
    else:
        objective_desc = _objective_desc(ObjectiveWeights(0, 0, 0, 0), algo_name, class_id)

    try:
        print(
            f"[RUN] scenario={scenario_name} algo={algo_name} class={class_id} obj={objective_desc}",
            flush=True,
        )
        metrics, schedule_json_path, _ = run_single_scheduling(
            problem_json=scenario_json,
            weather_config=job.get("weather_config"),
            class_id=class_id,
            algo_name=algo_name,
            placement_mode=placement_mode,
            downlink_duration_ratio=downlink_duration_ratio,
            unassigned_penalty=unassigned_penalty,
            agility_profile=agility_profile,
            non_agile_transition_s=non_agile_transition_s,
            objective_weights=objective_weights,
            cfg_overrides=cfg_overrides,
            schedule_dir=schedule_dir,
            rl_model_path=rl_model_path,
            rl_device=rl_device,
            rl_max_actions=rl_max_actions,
            rl_unassigned_penalty=unassigned_penalty,
        )

        plan_rel = schedule_json_path.name
        try:
            plan_rel = str(schedule_json_path.relative_to(SCHEDULE_DIR))
        except Exception:
            pass

        row = {
            "scenario_name": scenario_name,
            "algo_name": algo_name,
            "class_id": class_id,
            "objective": objective_desc,
            "TP": metrics.task_profit,
            "TCR": metrics.task_completion_rate,
            "BD": metrics.balance_degree,
            "TM": metrics.timeliness_metric,
            "RT": metrics.runtime_efficiency,
            "GAP": metrics.mip_gap,
            "plan": plan_rel,
            "note": "",
            "scenario_file": scenario_file,
        }
        return row

    except Exception as e:
        return {
            "scenario_name": scenario_name,
            "algo_name": algo_name,
            "class_id": class_id,
            "objective": objective_desc,
            "TP": "",
            "TCR": "",
            "BD": "",
            "TM": "",
            "RT": "",
            "GAP": "",
            "plan": "",
            "note": f"ERROR: {e}",
            "scenario_file": scenario_file,
        }

def run_benchmark(
    placement_mode: str = "earliest",
    downlink_duration_ratio: float = 1.0,
    unassigned_penalty: float = 1000.0,
    agility_profile: str = "Standard-Agility",
    non_agile_transition_s: float = 10.0,
    rl_do_train: bool = False,
    rl_do_test: bool = True,
    rl_train_episodes: int = 3000,
    max_workers_mip: int = 10,
    max_workers_rl: int = 1,
    max_workers_other: int = 10,
    selected_algos: list[str] | None = None,
    custom_objective_loop: list[ObjectiveWeights] | None = None,
    alns_cfg_overrides: dict | None = None,
    seed_offset: int = 0,
    scenario_dir: Path | None = None,
    schedule_dir: Path | None = None,
    weather_config: dict | None = None,
    rl_training_weather_config: dict | None = None,
):
    """Core pipeline execution function."""
    scenario_root = (Path(scenario_dir) if scenario_dir is not None else SCENARIO_DIR).resolve()
    schedule_root = (Path(schedule_dir) if schedule_dir is not None else SCHEDULE_DIR).resolve()
    weather_cfg = resolve_weather_config(weather_config)
    training_weather_cfg = resolve_weather_config(rl_training_weather_config)
    if weather_cfg.enabled:
        schedule_root = schedule_root / weather_cfg.output_tag
    
    # ---------------------------------------------
    # Hardcoded internal RL setups that are rarely modified
    # ---------------------------------------------
    rl_train_device = _get_torch_device_prefer_cuda()
    rl_train_gpu_id = 0
    rl_resample_every_episodes = 10
    rl_save_every_episodes = 100
    rl_resume_if_exists = True
    rl_rollout_steps = 2048
    rl_max_actions = 1024
    rl_reward_scale = 10.0
    rl_train_base_seed = 0
    rl_model_prefix = "ppo_model"
    rl_train_for_each_objective = False  # Train an independent model for each objective

    rl_test_device = _get_torch_device_prefer_cuda()
    test_model_paths: list[Path] = [
        MODELS_DIR / "ppo_model_p1_c0_t0_b0.pt"
    ]
    # ---------------------------------------------

    # List of all supported algorithms
    all_algo_specs = [
        {"class_id": 1, "algo_name": "mip", "cfg_overrides": {}},

        {"class_id": 2, "algo_name": "completion_first", "cfg_overrides": {}},
        {"class_id": 2, "algo_name": "profit_first", "cfg_overrides": {}},
        {"class_id": 2, "algo_name": "balance_first", "cfg_overrides": {}},
        {"class_id": 2, "algo_name": "timeliness_first", "cfg_overrides": {}},

        {"class_id": 3, "algo_name": "sa", "cfg_overrides": {}},
        {"class_id": 3, "algo_name": "ga", "cfg_overrides": {}},
        {"class_id": 3, "algo_name": "aco", "cfg_overrides": {}},
        {"class_id": 3, "algo_name": "alns", "cfg_overrides": dict(alns_cfg_overrides or {})},

        {"class_id": 4, "algo_name": "ppo", "cfg_overrides": {}},
    ]

    # Filter algorithms based on selected_algos
    if selected_algos:
        algo_specs = [spec for spec in all_algo_specs if spec["algo_name"] in selected_algos]
        if not algo_specs:
            print(f"[WARN] No matched algorithms found for {selected_algos}. Please check algorithm names.")
            return
    else:
        # Default to running all algorithms if none are specified
        algo_specs = all_algo_specs

    # Apply custom objective loops if provided, otherwise default to a predefined set
    if custom_objective_loop:
        objective_loop = custom_objective_loop
    else:
        objective_loop = [
            ObjectiveWeights(w_profit=1.0, w_completion=0.0, w_timeliness=0.0, w_balance=0.0),
            ObjectiveWeights(w_profit=0.0, w_completion=1.0, w_timeliness=0.0, w_balance=0.0),
            # ObjectiveWeights(w_profit=0.0, w_completion=0.0, w_timeliness=0.0, w_balance=1.0),
            # ObjectiveWeights(w_profit=0.0, w_completion=0.0, w_timeliness=1.0, w_balance=0.0),
            ObjectiveWeights(w_profit=0.25, w_completion=0.25, w_timeliness=0.25, w_balance=0.25),
        ]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    schedule_root.mkdir(parents=True, exist_ok=True)

    # =========================================================
    # Phase 1: RL (PPO) training workflow, executed when needed
    # =========================================================
    rl_enabled_in_specs = any(spec["class_id"] == 4 for spec in algo_specs)

    if rl_enabled_in_specs and rl_do_train:
        print("[INFO] ================= RL TRAINING START =================")
        weights_list = objective_loop if rl_train_for_each_objective else [ObjectiveWeights(1.0, 0.0, 0.0, 0.0)]
        trained_models = []

        for idx, ow in enumerate(weights_list):
            ow_n = ow.normalized()
            obj_desc = _objective_desc(ow_n, "ppo", 4)
            seed = int(rl_train_base_seed) + idx * 1000

            model_path = MODELS_DIR / (
                f"{rl_model_prefix}_p{ow_n.w_profit:g}_c{ow_n.w_completion:g}_t{ow_n.w_timeliness:g}_b{ow_n.w_balance:g}.pt"
            )
            if training_weather_cfg.enabled:
                model_path = model_path.with_name(
                    model_path.stem + "_" + training_weather_cfg.output_tag + model_path.suffix)

            print(f"[PPO][TRAIN] obj={obj_desc} model={model_path.name}")
            # Synchronous training prevents GPU resource contention caused by multiprocessing
            mpth = _train_one_process(
                run_id=idx,
                device=rl_train_device,
                model_path=model_path,
                episodes=rl_train_episodes,
                rollout_steps=rl_rollout_steps,
                max_actions=rl_max_actions,
                placement_mode=placement_mode,
                downlink_ratio=downlink_duration_ratio,
                unassigned_penalty=unassigned_penalty,
                objective_weights=ow_n,
                reward_scale=rl_reward_scale,
                seed=seed,
                non_agile_transition_s=non_agile_transition_s,
                resample_every_episodes=rl_resample_every_episodes,
                save_every_episodes=rl_save_every_episodes,
                resume_if_exists=rl_resume_if_exists,
                training_weather_config=dict(vars(training_weather_cfg)),
                cuda_visible_devices=str(int(rl_train_gpu_id)) if rl_train_device.startswith("cuda") else None,
            )
            trained_models.append(Path(mpth))
            print(f"[PPO][TRAIN] done: {mpth}")

        print("[INFO] ================= RL TRAINING END =================")

        # The trained models are automatically included in the subsequent benchmarking test phase
        if rl_do_test:
            test_model_paths = trained_models
        elif all(spec["class_id"] == 4 for spec in algo_specs):
            return

    # =========================================================
    # Phase 2: Scenario loading and algorithm evaluation
    # =========================================================
    scenario_paths = _list_scenario_jsons(scenario_root)
    if not scenario_paths:
        raise FileNotFoundError(f"No Scenario_*.json files found in {scenario_root}")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = schedule_root / f"runlog_batch_{timestamp}_{time.time_ns() % 1000000000:09d}_seed{seed_offset}.txt"

    header, sep = _format_header_line()
    with log_path.open("w", encoding="utf-8") as f:
        f.write("Satellite Benchmark Batch Run Log\n")
        f.write(f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Scenario dir: {scenario_root}\n")
        f.write(f"Placement mode: {placement_mode}\n")
        f.write(f"Agility profile: {agility_profile}\n")
        f.write(f"Non-agile transition (s): {non_agile_transition_s}\n")
        f.write(f"Downlink ratio: {downlink_duration_ratio}\n")
        f.write(f"Unassigned penalty: {unassigned_penalty}\n")
        f.write(f"Parallel: mip={max_workers_mip}, rl={max_workers_rl}, other={max_workers_other}\n")
        f.write(f"Algorithms: {selected_algos if selected_algos else 'ALL'}\n")
        f.write(f"Seed offset: {seed_offset}\n")
        f.write(f"ALNS overrides: {alns_cfg_overrides or {}}\n")
        f.write(f"Weather mask: {vars(weather_cfg)}\n")
        f.write(f"PPO training weather: {vars(training_weather_cfg)}\n")
        f.write("\n")
        f.write(sep + "\n")
        f.write(header + "\n")
        f.write(sep + "\n")

    mip_jobs: list[dict[str, Any]] = []
    rl_jobs: list[dict[str, Any]] = []
    other_jobs: list[dict[str, Any]] = []

    rl_skipped_warned = False

    for scenario_json in scenario_paths:
        scenario_name = scenario_json.stem

        rel_parent = scenario_json.parent.relative_to(scenario_root) if scenario_json.parent != scenario_root else Path(
            ".")
        scenario_schedule_dir = schedule_root / rel_parent
        scenario_rl_dir = schedule_root / rel_parent
        # Keep independent seeded runs from overwriting previous plans.
        if seed_offset:
            scenario_schedule_dir = scenario_schedule_dir / f"seed_offset_{seed_offset}"
            scenario_rl_dir = scenario_rl_dir / f"seed_offset_{seed_offset}"

        for spec in algo_specs:
            class_id = int(spec["class_id"])
            algo_name = str(spec["algo_name"])
            cfg_overrides = dict(spec.get("cfg_overrides", {}) or {})

            if class_id in (1, 3):
                if class_id == 1:
                    sat_count = _sat_count_from_scenario_name(scenario_name)
                    if sat_count is not None and sat_count > 20:
                        for ow in objective_loop:
                            objective_desc = _objective_desc(ow, algo_name, class_id)
                            note = f"SKIPPED: Sats={sat_count} > 20 (MIP disabled)"
                            print(
                                f"[SKIP] scenario={scenario_name} algo={algo_name} class={class_id} obj={objective_desc} -> {note}")
                            _append_runlog_row(
                                log_path,
                                {
                                    "scenario_name": scenario_name,
                                    "algo_name": algo_name,
                                    "class_id": class_id,
                                    "objective": objective_desc,
                                    "TP": "", "TCR": "", "BD": "", "TM": "", "RT": "", "GAP": "", "plan": "",
                                    "note": note,
                                    "scenario_file": str(scenario_json),
                                },
                            )
                        continue

                base_seed = (_stable_seed(f"{scenario_name}|{algo_name}") + seed_offset) & 0x7FFFFFFF

                for ow in objective_loop:
                    cfg_overrides_job = dict(cfg_overrides)
                    cfg_overrides_job.setdefault("seed", base_seed)

                    job = {
                        "scenario_json": str(scenario_json), "scenario_name": scenario_name,
                        "scenario_file": str(scenario_json),
                        "class_id": class_id, "algo_name": algo_name, "placement_mode": placement_mode,
                        "downlink_duration_ratio": downlink_duration_ratio, "unassigned_penalty": unassigned_penalty,
                        "agility_profile": agility_profile, "non_agile_transition_s": non_agile_transition_s,
                        "objective_weights": (ow.w_profit, ow.w_completion, ow.w_timeliness, ow.w_balance),
                        "cfg_overrides": cfg_overrides_job, "schedule_dir": str(scenario_schedule_dir),
                    }
                    if class_id == 1:
                        mip_jobs.append(job)
                    else:
                        other_jobs.append(job)

            elif class_id == 2:
                cfg_overrides = dict(cfg_overrides)
                cfg_overrides.setdefault("seed", (_stable_seed(f"{scenario_name}|{algo_name}") + seed_offset) & 0x7FFFFFFF)
                other_jobs.append(
                    {
                        "scenario_json": str(scenario_json), "scenario_name": scenario_name,
                        "scenario_file": str(scenario_json),
                        "class_id": class_id, "algo_name": algo_name, "placement_mode": placement_mode,
                        "downlink_duration_ratio": downlink_duration_ratio, "unassigned_penalty": unassigned_penalty,
                        "agility_profile": agility_profile, "non_agile_transition_s": non_agile_transition_s,
                        "objective_weights": (0.0, 0.0, 0.0, 0.0), "cfg_overrides": cfg_overrides,
                        "schedule_dir": str(scenario_schedule_dir),
                    }
                )

            elif class_id == 4:
                if not rl_do_test:
                    continue

                if not test_model_paths:
                    if not rl_skipped_warned:
                        print("[WARN] algo_specs includes PPO (class_id=4), but test_model_paths is not configured. Skipping RL test phase.")
                        rl_skipped_warned = True
                    continue

                for model_path in test_model_paths:
                    if not model_path.exists():
                        print(f"[SKIP] RL model file not found: {model_path}")
                        continue

                    ow = _parse_weights_from_model_name(model_path.name)
                    if ow is None:
                        ow = ObjectiveWeights(1.0, 0.0, 0.0, 0.0)

                    rl_jobs.append(
                        {
                            "scenario_json": str(scenario_json), "scenario_name": scenario_name,
                            "scenario_file": str(scenario_json),
                            "class_id": class_id, "algo_name": algo_name, "placement_mode": placement_mode,
                            "downlink_duration_ratio": downlink_duration_ratio,
                            "unassigned_penalty": unassigned_penalty,
                            "agility_profile": agility_profile, "non_agile_transition_s": non_agile_transition_s,
                            "objective_weights": (ow.w_profit, ow.w_completion, ow.w_timeliness, ow.w_balance),
                            "cfg_overrides": cfg_overrides, "schedule_dir": str(scenario_rl_dir),
                            "rl_model_path": str(model_path), "rl_device": rl_test_device,
                            "rl_max_actions": rl_max_actions,
                        }
                    )

    for job in mip_jobs + rl_jobs + other_jobs:
        job["weather_config"] = dict(vars(weather_cfg))

    future_to_pool: dict[Any, str] = {}
    ex_mip = ProcessPoolExecutor(max_workers=max_workers_mip) if (max_workers_mip > 0 and mip_jobs) else None
    ex_rl = ProcessPoolExecutor(max_workers=max_workers_rl) if (max_workers_rl > 0 and rl_jobs) else None
    ex_other = ProcessPoolExecutor(max_workers=max_workers_other) if (max_workers_other > 0 and other_jobs) else None

    try:
        if ex_mip is not None:
            for job in mip_jobs:
                fut = ex_mip.submit(_worker_run_single, job)
                future_to_pool[fut] = "mip"
        if ex_rl is not None:
            for job in rl_jobs:
                fut = ex_rl.submit(_worker_run_single, job)
                future_to_pool[fut] = "rl"
        if ex_other is not None:
            for job in other_jobs:
                fut = ex_other.submit(_worker_run_single, job)
                future_to_pool[fut] = "other"

        for fut in as_completed(list(future_to_pool.keys())):
            row = fut.result()
            _append_runlog_row(log_path, row)

    finally:
        if ex_mip is not None:
            ex_mip.shutdown(wait=True)
        if ex_rl is not None:
            ex_rl.shutdown(wait=True)
        if ex_other is not None:
            ex_other.shutdown(wait=True)

    print(f"[INFO] run log saved: {log_path}")

# ----------------------------------------------------------------------------
# Entry point (Supports both CLI args and hardcoded execution)
# 
# Example CLI Usage:
# python main_scheduler.py --algos mip sa ga
# python main_scheduler.py --algos completion_first profit_first balance_first timeliness_first
# python main_scheduler.py --algos ppo --workers_rl 4
# python main_scheduler.py --workers_other 8
# python main_scheduler.py --algos mip sa --weights 1.0 0.0 0.0 0.0 0.25 0.25 0.25 0.25
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        import multiprocessing as _mp
        _mp.freeze_support()
    except Exception:
        pass

    # If arguments are provided when running the script, use the CLI parsing mode
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="Satellite Scheduling Benchmark Batch Runner")
        
        # Algorithm selection parameter
        parser.add_argument("--algos", nargs="+", type=str,
                            help="List of algorithms to run (e.g., mip sa ga aco alns ppo). If not set, runs all.")
        parser.add_argument("--alns_iterations", type=int, default=200)
        parser.add_argument("--alns_time_limit", type=float, default=None,
                            help="Optional ALNS search-time limit in seconds (excludes engine initialisation).")
        parser.add_argument("--seed_offset", type=int, default=0,
                            help="Offset scenario-derived seeds for classes 1, 2 and 3; nonzero runs use separate output folders.")
        parser.add_argument("--scenario_dir", type=Path, default=SCENARIO_DIR,
                            help="Directory containing Scenario_*.json files (searched recursively).")
        parser.add_argument("--schedule_dir", type=Path, default=SCHEDULE_DIR,
                            help="Directory for plans, plots, and batch logs.")
        parser.add_argument("--weather_mask", action="store_true",
                            help="Evaluate cloud-blocked observations after planning with all windows.")
        parser.add_argument("--cloud_fraction", type=float, default=0.2,
                            help="Fraction of whole observation windows to block, in [0, 1].")
        parser.add_argument("--weather_seed", type=int, default=0,
                            help="Mask seed, independent of algorithm search seeds.")
        parser.add_argument("--train_weather_mask", action="store_true",
                            help="Apply cloud outcome losses at the end of each PPO training episode.")
        parser.add_argument("--train_cloud_fraction", type=float, default=0.2)
        parser.add_argument("--train_weather_seed", type=int, default=0)
        
        parser.add_argument("--placement_mode", type=str, default="earliest", choices=["earliest", "center", "latest"],
                            help="Placement mode for scheduling (default: earliest)")
        parser.add_argument("--downlink_ratio", type=float, default=1.0,
                            help="Downlink duration ratio (default: 1.0)")
        parser.add_argument("--penalty", type=float, default=1000.0,
                            help="Unassigned penalty (default: 1000.0)")
        parser.add_argument("--agility", type=str, default="Standard-Agility", 
                            choices=["High-Agility", "Standard-Agility", "Low-Agility", "Limited-Agility"],
                            help="Agility profile (default: Standard-Agility)")
        parser.add_argument("--transition_s", type=float, default=10.0,
                            help="Non-agile transition time in seconds (default: 10.0)")
        
        # Multi-objective weights configuration parameter
        parser.add_argument("--weights", nargs="+", type=float,
                            help="List of weights in groups of 4 (profit, completion, timeliness, balance). E.g., --weights 1 0 0 0 0.25 0.25 0.25 0.25")
        
        # RL parameters
        parser.add_argument("--rl_train", action="store_true", help="Enable RL (PPO) training phase")
        parser.add_argument("--skip_rl_test", action="store_true", help="Skip RL testing phase")
        parser.add_argument("--rl_episodes", type=int, default=3000, help="Number of RL training episodes (default: 3000)")
        
        # Concurrency parameters
        parser.add_argument("--workers_mip", type=int, default=10, help="Max workers for MIP (default: 10)")
        parser.add_argument("--workers_rl", type=int, default=1, help="Max workers for RL (default: 1)")
        parser.add_argument("--workers_other", type=int, default=10, help="Max workers for Heuristics/Meta-heuristics (default: 10)")

        args = parser.parse_args()

        # Parse the weights argument into a list of ObjectiveWeights instances
        parsed_weights = None
        if args.weights:
            if len(args.weights) % 4 != 0:
                print("[ERROR] --weights must be provided in multiples of 4 (Profit, Completion, Timeliness, Balance).")
                sys.exit(1)
            parsed_weights = [ObjectiveWeights(*args.weights[i:i+4]) for i in range(0, len(args.weights), 4)]

        run_benchmark(
            placement_mode=args.placement_mode,
            downlink_duration_ratio=args.downlink_ratio,
            unassigned_penalty=args.penalty,
            agility_profile=args.agility,
            non_agile_transition_s=args.transition_s,
            rl_do_train=args.rl_train,
            rl_do_test=not args.skip_rl_test,
            rl_train_episodes=args.rl_episodes,
            max_workers_mip=args.workers_mip,
            max_workers_rl=args.workers_rl,
            max_workers_other=args.workers_other,
            selected_algos=args.algos,
            custom_objective_loop=parsed_weights,
            alns_cfg_overrides={"max_iterations": args.alns_iterations, "time_limit_s": args.alns_time_limit},
            seed_offset=args.seed_offset,
            scenario_dir=args.scenario_dir,
            schedule_dir=args.schedule_dir,
            weather_config={"enabled": args.weather_mask, "blocked_fraction": args.cloud_fraction,
                            "seed": args.weather_seed},
            rl_training_weather_config={"enabled": args.train_weather_mask,
                "blocked_fraction": args.train_cloud_fraction, "seed": args.train_weather_seed},
        )

    # Otherwise, fall back to the original hardcoded script configuration mode
    else:
        # You can directly modify variables here as before
        placement_mode = "earliest"  # earliest / center / latest
        downlink_duration_ratio = 1.0
        unassigned_penalty = 1000.0
        agility_profile = "Standard-Agility"  # High-Agility / Standard-Agility / Low-Agility / Limited-Agility
        non_agile_transition_s = 10.0

        rl_do_train = False  # Whether to enable the training phase
        rl_do_test = True    # Whether to enable the evaluation and inference phase
        rl_train_episodes = 3000

        max_workers_mip = 10
        max_workers_rl = 1
        max_workers_other = 10
        
        # Specify algorithms to run in hardcoded mode; set to None to run all
        selected_algos = None  # Example: ["mip", "sa", "ga"]
        # Optional post-scheduling cloud outcomes shared by all selected algorithms.
        weather_config = {"enabled": False, "blocked_fraction": 0.2, "seed": 0}
        rl_training_weather_config = {"enabled": False, "blocked_fraction": 0.2, "seed": 0}

        # Define custom objective weights directly for the hardcoded mode
        custom_objective_loop = None 
        # Example:
        # custom_objective_loop = [
        #     ObjectiveWeights(1.0, 0.0, 0.0, 0.0),
        #     ObjectiveWeights(0.25, 0.25, 0.25, 0.25)
        # ]

        run_benchmark(
            placement_mode=placement_mode,
            downlink_duration_ratio=downlink_duration_ratio,
            unassigned_penalty=unassigned_penalty,
            agility_profile=agility_profile,
            non_agile_transition_s=non_agile_transition_s,
            rl_do_train=rl_do_train,
            rl_do_test=rl_do_test,
            rl_train_episodes=rl_train_episodes,
            max_workers_mip=max_workers_mip,
            max_workers_rl=max_workers_rl,
            max_workers_other=max_workers_other,
            selected_algos=selected_algos,
            custom_objective_loop=custom_objective_loop,
            weather_config=weather_config,
            rl_training_weather_config=rl_training_weather_config,
        )

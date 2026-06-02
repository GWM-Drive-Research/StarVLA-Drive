"""Parallel NAVSIM PDM scorer for OneVL submission artifacts.

This tool ports the official NAVSIM ``run_pdm_score_from_submission.py`` scoring
path and keeps the same devkit metric cache, simulator, scorer, traffic-agent
policy, scene aggregation, and CSV schema. The only behavioral change is that
independent token-level ``pdm_score`` calls run in worker processes.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import time
import traceback
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_onevl_navsim_parallel_score_v1"

_WORKER_CFG: Any = None
_WORKER_LOADER: Any = None
_WORKER_POLICY: Any = None
_WORKER_SCORER: Any = None
_WORKER_SIMULATOR: Any = None


def run_parallel_navsim_score(
    *,
    submission_file_path: str | Path,
    metric_cache_path: str | Path,
    navsim_devkit_root: str | Path,
    output_dir: str | Path,
    output_csv: str | Path | None = None,
    input_raw_pickle: str | Path | None = None,
    raw_pickle: str | Path | None = None,
    progress_jsonl: str | Path | None = None,
    progress_interval: int = 256,
    workers: int = 8,
    chunksize: int = 4,
) -> dict[str, Any]:
    """Run official NAVSIM scoring functions with token-level multiprocessing."""

    _prepend_navsim_devkit(navsim_devkit_root)
    official = _official_submission_module()
    cfg = _compose_official_cfg(
        navsim_devkit_root=Path(navsim_devkit_root),
        submission_file_path=Path(submission_file_path),
        metric_cache_path=Path(metric_cache_path),
        output_dir=Path(output_dir),
    )

    from hydra.utils import instantiate
    from navsim.common.enums import SceneFrameType

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    simulator = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    assert simulator.proposal_sampling == scorer.proposal_sampling

    first_stage_output, second_stage_output = _read_submission(submission_file_path)
    raw_mapping = _get_reactive_all_mapping(cfg)
    aggregation_mode = "official_two_stage_extended" if raw_mapping is not None else "single_stage_average"
    tasks = [
        ("first", token, _trajectory_poses(trajectory))
        for token, trajectory in first_stage_output.items()
    ]
    if raw_mapping is not None:
        tasks.extend(
            [
                ("second", token, _trajectory_poses(trajectory))
                for token, trajectory in second_stage_output.items()
            ]
        )

    import pandas as pd

    worker_count = max(1, int(workers))
    started_at = time.time()
    if input_raw_pickle is not None:
        raw_pickle_path = Path(input_raw_pickle)
        pdm_score_df = pd.read_pickle(raw_pickle_path)
        if raw_pickle is not None and Path(raw_pickle) != raw_pickle_path:
            target_raw_pickle = Path(raw_pickle)
            target_raw_pickle.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw_pickle_path, target_raw_pickle)
            raw_pickle_path = target_raw_pickle
        _write_progress(
            progress_jsonl=progress_jsonl,
            completed=len(tasks),
            total=len(tasks),
            started_at=started_at,
            interval=1,
        )
    else:
        cfg_yaml = _cfg_to_yaml(cfg)
        if worker_count == 1:
            _init_worker(cfg_yaml, str(metric_cache_path), str(navsim_devkit_root))
            rows = []
            for index, task in enumerate(tasks, start=1):
                rows.append(_score_one_token(task))
                _write_progress(
                    progress_jsonl=progress_jsonl,
                    completed=index,
                    total=len(tasks),
                    started_at=started_at,
                    interval=progress_interval,
                )
        else:
            with mp.get_context("spawn").Pool(
                processes=worker_count,
                initializer=_init_worker,
                initargs=(cfg_yaml, str(metric_cache_path), str(navsim_devkit_root)),
            ) as pool:
                rows = []
                for index, row in enumerate(
                    pool.imap_unordered(_score_one_token, tasks, chunksize=max(1, chunksize)),
                    start=1,
                ):
                    rows.append(row)
                    _write_progress(
                        progress_jsonl=progress_jsonl,
                        completed=index,
                        total=len(tasks),
                        started_at=started_at,
                        interval=progress_interval,
                    )
        pdm_score_df = pd.concat(rows, ignore_index=True)
        if raw_pickle is not None:
            raw_pickle_path = Path(raw_pickle)
            raw_pickle_path.parent.mkdir(parents=True, exist_ok=True)
            pdm_score_df.to_pickle(raw_pickle_path)
        else:
            raw_pickle_path = None

    if raw_mapping is not None:
        all_mappings: dict[tuple[str, str], list[tuple[str, str]]] = {}
        first_tokens = set(first_stage_output)
        for orig_token, prev_token, two_stage_pairs in raw_mapping:
            if prev_token in first_tokens or orig_token in first_tokens:
                all_mappings[(orig_token, prev_token)] = [tuple(pair) for pair in two_stage_pairs]

        pdm_score_df = official.create_scene_aggregators(
            all_mappings,
            pdm_score_df,
            instantiate(cfg.simulator.proposal_sampling),
        )
        pdm_score_df = official.compute_final_scores(pdm_score_df)
        pseudo_closed_loop_valid = True
        pdm_score_df = _finalize_two_stage_scores(
            official=official,
            pdm_score_df=pdm_score_df,
            score_cols=_official_score_columns(pdm_score_df),
            all_mappings=all_mappings,
            pseudo_closed_loop_valid=pseudo_closed_loop_valid,
        )
    else:
        pdm_score_df = _finalize_single_stage_scores(pdm_score_df)

    num_successful_scenarios = int(pdm_score_df[pdm_score_df["token"] != "average"]["valid"].sum())
    num_failed_scenarios = int((~pdm_score_df[pdm_score_df["token"] != "average"]["valid"]).sum())
    failed_tokens = (
        pdm_score_df[(pdm_score_df["token"] != "average") & (~pdm_score_df["valid"])]["token"].to_list()
        if num_failed_scenarios
        else []
    )

    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    csv_path = output / f"{timestamp}.csv"
    pdm_score_df.to_csv(csv_path)
    if output_csv is not None:
        output_csv_path = Path(output_csv)
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        pdm_score_df.to_csv(output_csv_path)
    else:
        output_csv_path = csv_path

    final_score, final_score_source = _extract_primary_score(pdm_score_df)
    return {
        "format": FORMAT_VERSION,
        "submission_file_path": str(submission_file_path),
        "metric_cache_path": str(metric_cache_path),
        "navsim_devkit_root": str(navsim_devkit_root),
        "output_csv": str(output_csv_path),
        "timestamped_csv": str(csv_path),
        "raw_pickle": str(raw_pickle_path) if raw_pickle_path is not None else "",
        "workers": worker_count,
        "chunksize": chunksize,
        "aggregation_mode": aggregation_mode,
        "first_stage_tokens": len(first_stage_output),
        "second_stage_tokens": len(second_stage_output),
        "num_successful_scenarios": num_successful_scenarios,
        "num_failed_scenarios": num_failed_scenarios,
        "failed_tokens": failed_tokens[:20],
        "failed_tokens_count": len(failed_tokens),
        "primary_metric_name": "pdms",
        "primary_metric": final_score,
        "primary_metric_source": final_score_source,
        "extended_pdm_score_combined": final_score if final_score_source == "extended_pdm_score_combined" else None,
        "single_stage_average_score": final_score if final_score_source == "average" else None,
        "claim_boundary": (
            "Uses official NAVSIM devkit scoring and aggregation functions with StarVLA token-level "
            "multiprocessing. Keep exact official script runs as a separate evidence surface when required."
        ),
    }


def _write_progress(
    *,
    progress_jsonl: str | Path | None,
    completed: int,
    total: int,
    started_at: float,
    interval: int,
) -> None:
    if progress_jsonl is None or (completed != total and completed % max(1, interval) != 0):
        return
    path = Path(progress_jsonl)
    path.parent.mkdir(parents=True, exist_ok=True)
    elapsed = time.time() - started_at
    payload = {
        "completed": completed,
        "total": total,
        "elapsed_sec": elapsed,
        "items_per_sec": completed / elapsed if elapsed > 0 else 0.0,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _get_reactive_all_mapping(cfg: Any) -> Any | None:
    from omegaconf import OmegaConf

    if not OmegaConf.select(cfg, "train_test_split.reactive_all_mapping"):
        return None
    return cfg.train_test_split.reactive_all_mapping


def _official_score_columns(pdm_score_df: Any) -> list[str]:
    from navsim.common.dataclasses import PDMResults

    return [
        column
        for column in pdm_score_df.columns
        if (
            any(score.name in column for score in fields(PDMResults))
            or column == "two_frame_extended_comfort"
            or column == "score"
        )
        and column != "pdm_score"
    ]


def _finalize_two_stage_scores(
    *,
    official: Any,
    pdm_score_df: Any,
    score_cols: list[str],
    all_mappings: dict[tuple[str, str], list[tuple[str, str]]],
    pseudo_closed_loop_valid: bool,
) -> Any:
    from navsim.common.enums import SceneFrameType
    import pandas as pd

    pcl_group_score, pcl_stage1_score, pcl_stage2_score = official.calculate_individual_mapping_scores(
        pdm_score_df[score_cols + ["token", "weight"]],
        all_mappings,
    )

    for column in score_cols:
        stage_one_mask = pdm_score_df["frame_type"] == SceneFrameType.ORIGINAL
        stage_two_mask = pdm_score_df["frame_type"] == SceneFrameType.SYNTHETIC
        pdm_score_df.loc[stage_one_mask, f"{column}_stage_one"] = pdm_score_df.loc[stage_one_mask, column]
        pdm_score_df.loc[stage_two_mask, f"{column}_stage_two"] = pdm_score_df.loc[stage_two_mask, column]

    pdm_score_df.drop(columns=score_cols, inplace=True)
    pdm_score_df["score"] = pdm_score_df["score_stage_one"].combine_first(pdm_score_df["score_stage_two"])
    pdm_score_df.drop(columns=["score_stage_one", "score_stage_two"], inplace=True)

    stage1_cols = [f"{column}_stage_one" for column in score_cols if column != "score"]
    stage2_cols = [f"{column}_stage_two" for column in score_cols if column != "score"]
    score_cols = stage1_cols + stage2_cols + ["score"]
    pdm_score_df = pdm_score_df[["token", "valid"] + score_cols]
    return pd.concat(
        [
            pdm_score_df,
            _summary_rows(
                columns=pdm_score_df.columns,
                pseudo_closed_loop_valid=pseudo_closed_loop_valid,
                pcl_group_score=pcl_group_score,
                pcl_stage1_score=pcl_stage1_score,
                pcl_stage2_score=pcl_stage2_score,
            ),
        ],
        ignore_index=True,
    )


def _finalize_single_stage_scores(pdm_score_df: Any) -> Any:
    """Match upstream OneVL/NAVSIM single-stage CSV shape when no reactive mapping exists."""

    import pandas as pd

    first_stage = pdm_score_df[pdm_score_df["starvla_score_stage"] == "first"].copy()
    if "score" not in first_stage.columns and "pdm_score" in first_stage.columns:
        first_stage["score"] = first_stage["pdm_score"]
    score_cols = [
        column
        for column in [
            "no_at_fault_collisions",
            "drivable_area_compliance",
            "ego_progress",
            "time_to_collision_within_bound",
            "comfort",
            "driving_direction_compliance",
            "score",
        ]
        if column in first_stage.columns
    ]
    output = first_stage[["token", "valid"] + score_cols].reset_index(drop=True)
    average = pd.Series(index=output.columns, dtype=object)
    average["token"] = "average"
    average["valid"] = False
    valid_rows = output[output["valid"] == True]  # noqa: E712 - preserve pandas scalar comparison.
    for column in score_cols:
        average[column] = valid_rows[column].mean()
    return pd.concat([output, pd.DataFrame([average])], ignore_index=True)


def _extract_primary_score(pdm_score_df: Any) -> tuple[float, str]:
    """Return the official two-stage PDMS row or the single-stage average row."""

    return _extract_primary_score_from_rows(pdm_score_df.to_dict("records"))


def _extract_primary_score_from_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[float, str]:
    for source in ("extended_pdm_score_combined", "average"):
        for index, row in enumerate(rows):
            if str(row.get("token", "")).strip() == source:
                return _score_value(row, index), source
    valid_scores = [
        _score_value(row, index)
        for index, row in enumerate(rows)
        if _row_is_true(row.get("valid")) and not str(row.get("token", "")).startswith("extended_pdm_score_")
    ]
    if not valid_scores:
        raise ValueError("NAVSIM scorer output has no combined, average, or valid scenario score rows")
    return sum(valid_scores) / len(valid_scores), "valid_scenario_score_mean"


def _row_is_true(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _score_value(row: Mapping[str, Any], index: int) -> float:
    try:
        return float(row["score"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"NAVSIM scorer row {index} has invalid score: {row.get('score')!r}") from exc


def _summary_rows(
    *,
    columns: Iterable[str],
    pseudo_closed_loop_valid: bool,
    pcl_group_score: Any,
    pcl_stage1_score: Any,
    pcl_stage2_score: Any,
) -> Any:
    import pandas as pd

    summary_rows = []
    stage1_row = pd.Series(index=columns, dtype=object)
    stage1_row["token"] = "extended_pdm_score_stage_one"
    stage1_row["valid"] = pseudo_closed_loop_valid
    stage1_row["score"] = pcl_stage1_score.get("score", float("nan"))
    for column in pcl_stage1_score.index:
        if column not in ["token", "valid", "score"]:
            stage1_row[f"{column}_stage_one"] = pcl_stage1_score[column]
    summary_rows.append(stage1_row)

    stage2_row = pd.Series(index=columns, dtype=object)
    stage2_row["token"] = "extended_pdm_score_stage_two"
    stage2_row["valid"] = pseudo_closed_loop_valid
    stage2_row["score"] = pcl_stage2_score.get("score", float("nan"))
    for column in pcl_stage2_score.index:
        if column not in ["token", "valid", "score"]:
            stage2_row[f"{column}_stage_two"] = pcl_stage2_score[column]
    summary_rows.append(stage2_row)

    combined_row = pd.Series(index=columns, dtype=object)
    combined_row["token"] = "extended_pdm_score_combined"
    combined_row["valid"] = pseudo_closed_loop_valid
    combined_row["score"] = pcl_group_score["score"]
    for column in pcl_stage1_score.index:
        if column not in ["token", "valid", "score"]:
            combined_row[f"{column}_stage_one"] = pcl_stage1_score[column]
    for column in pcl_stage2_score.index:
        if column not in ["token", "valid", "score"]:
            combined_row[f"{column}_stage_two"] = pcl_stage2_score[column]
    summary_rows.append(combined_row)
    return pd.DataFrame(summary_rows)


def _read_submission(submission_file_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with Path(submission_file_path).open("rb") as handle:
        submission_data = pickle.load(handle)
    first_stage_output = submission_data["first_stage_predictions"]
    second_stage_output = submission_data["second_stage_predictions"]
    if len(first_stage_output) != 1 or len(second_stage_output) != 1:
        raise ValueError("multi-seed NAVSIM submissions are not supported")
    return first_stage_output[0], second_stage_output[0]


def _trajectory_poses(trajectory: Any) -> list[list[float]]:
    return [[float(value) for value in point] for point in trajectory.poses.tolist()]


def _init_worker(cfg_yaml: str, metric_cache_path: str, navsim_devkit_root: str) -> None:
    _prepend_navsim_devkit(navsim_devkit_root)
    global _WORKER_CFG, _WORKER_LOADER, _WORKER_POLICY, _WORKER_SCORER, _WORKER_SIMULATOR
    from hydra.utils import instantiate
    from navsim.common.dataloader import MetricCacheLoader
    from omegaconf import OmegaConf

    _WORKER_CFG = OmegaConf.create(cfg_yaml)
    _WORKER_LOADER = MetricCacheLoader(Path(metric_cache_path))
    _WORKER_SIMULATOR = instantiate(_WORKER_CFG.simulator)
    _WORKER_SCORER = instantiate(_WORKER_CFG.scorer)
    _WORKER_POLICY = instantiate(_WORKER_CFG.traffic_agents_policy.reactive, _WORKER_SIMULATOR.proposal_sampling)


def _score_one_token(task: tuple[str, str, Sequence[Sequence[float]]]) -> Any:
    stage, token, poses = task
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from navsim.common.dataclasses import PDMResults, Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    import numpy as np
    import pandas as pd

    try:
        metric_cache = _WORKER_LOADER.get_from_token(token)
        trajectory = Trajectory(np.asarray(poses, dtype=np.float32))
        score_row, ego_simulated_states = pdm_score(
            metric_cache=metric_cache,
            model_trajectory=trajectory,
            future_sampling=_WORKER_SIMULATOR.proposal_sampling,
            simulator=_WORKER_SIMULATOR,
            scorer=_WORKER_SCORER,
            traffic_agents_policy=_WORKER_POLICY,
        )
        score_row["valid"] = True
        score_row["log_name"] = metric_cache.log_name
        score_row["frame_type"] = metric_cache.scene_type
        score_row["start_time"] = metric_cache.timepoint.time_s
        end_pose = StateSE2(
            x=trajectory.poses[-1, 0],
            y=trajectory.poses[-1, 1],
            heading=trajectory.poses[-1, 2],
        )
        absolute_endpoint = relative_to_absolute_poses(metric_cache.ego_state.rear_axle, [end_pose])[0]
        score_row["endpoint_x"] = absolute_endpoint.x
        score_row["endpoint_y"] = absolute_endpoint.y
        score_row["start_point_x"] = metric_cache.ego_state.rear_axle.x
        score_row["start_point_y"] = metric_cache.ego_state.rear_axle.y
        score_row["ego_simulated_states"] = [ego_simulated_states]
    except Exception:
        traceback.print_exc()
        score_row = pd.DataFrame([PDMResults.get_empty_results()])
        score_row["valid"] = False
    score_row["token"] = token
    score_row["starvla_score_stage"] = stage
    return score_row


def _compose_official_cfg(
    *,
    navsim_devkit_root: Path,
    submission_file_path: Path,
    metric_cache_path: Path,
    output_dir: Path,
) -> Any:
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    config_dir = navsim_devkit_root / "navsim" / "planning" / "script" / "config" / "pdm_scoring"
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(
            config_name="default_run_pdm_score_from_submission",
            overrides=[
                f"submission_file_path={submission_file_path}",
                f"metric_cache_path={metric_cache_path}",
                f"output_dir={output_dir}",
            ],
        )


def _cfg_to_yaml(cfg: Any) -> str:
    from omegaconf import OmegaConf

    return OmegaConf.to_yaml(cfg, resolve=False)


def _official_submission_module() -> Any:
    from navsim.planning.script import run_pdm_score_from_submission

    return run_pdm_score_from_submission


def _prepend_navsim_devkit(navsim_devkit_root: str | Path) -> None:
    devkit = Path(navsim_devkit_root)
    if not devkit.exists():
        raise FileNotFoundError(f"NAVSIM devkit root does not exist: {devkit}")
    devkit_path = str(devkit)
    if devkit_path not in sys.path:
        sys.path.insert(0, devkit_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run parallel NAVSIM PDM scoring for OneVL submission.pkl.")
    parser.add_argument("--submission-file-path", required=True)
    parser.add_argument("--metric-cache-path", required=True)
    parser.add_argument("--navsim-devkit-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-csv")
    parser.add_argument("--output-json")
    parser.add_argument(
        "--input-raw-pickle",
        help="Reuse a previously written raw token-level score pickle and only rerun final aggregation/reporting.",
    )
    parser.add_argument("--raw-pickle")
    parser.add_argument("--progress-jsonl")
    parser.add_argument("--progress-interval", type=int, default=256)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--chunksize", type=int, default=4)
    args = parser.parse_args(argv)

    payload = run_parallel_navsim_score(
        submission_file_path=args.submission_file_path,
        metric_cache_path=args.metric_cache_path,
        navsim_devkit_root=args.navsim_devkit_root,
        output_dir=args.output_dir,
        output_csv=args.output_csv,
        input_raw_pickle=args.input_raw_pickle,
        raw_pickle=args.raw_pickle,
        progress_jsonl=args.progress_jsonl,
        progress_interval=args.progress_interval,
        workers=args.workers,
        chunksize=args.chunksize,
    )
    if args.output_json:
        output_json = Path(args.output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

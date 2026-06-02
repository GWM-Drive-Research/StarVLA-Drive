"""Build a StarVLA-managed end-to-end OneVL reproduction command plan."""

from __future__ import annotations

import argparse
import json
import os
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.tools.resolve_onevl_assets import asset_entry_by_env, resolve_onevl_assets

FORMAT_VERSION = "starvla_onevl_reproduction_plan_v1"

DEFAULT_OUTPUT_ROOT = "outputs/starvla_drive"
DEFAULT_MANIFEST = "examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_NAVSIM_REF_JSON = "third_party/onevl/output/navsim/navsim_results_eval.json"
DEFAULT_NAVSIM_TOKEN_MAP_CSV = "third_party/onevl/output/navsim/navsim_results_eval.csv"
DEFAULT_UPSTREAM_NAVSIM_TEST_JSON = "third_party/onevl/test_data/navsim_test.json"
DOWNLOADABLE_REQUIREMENT_STATUS = "will_download"

REQUIRED_INPUTS = (
    ("STARVLA_ONEVL_MODEL_PATH", "inference"),
    ("STARVLA_ONEVL_IMAGE_BASE_PATH", "inference"),
    ("STARVLA_ONEVL_NAVSIM_REF_JSON", "inference"),
    ("STARVLA_ONEVL_NAVSIM_SCORE_CSV", "official_metric"),
    ("STARVLA_ONEVL_QWEN3VL_4B", "training"),
    ("STARVLA_ONEVL_VISUAL_AUX_DECODER", "training"),
    ("STARVLA_ONEVL_TRAIN_JSONL", "training"),
)


def build_onevl_reproduction_plan(
    *,
    repo_root: str | Path = ".",
    env: Mapping[str, str] | None = None,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    action_horizon: int = 8,
    action_dim: int = 3,
    python: str = "python3",
) -> dict[str, Any]:
    """Return the executable command plan for OneVL parity work."""

    root = Path(repo_root)
    environment = dict(os.environ if env is None else env)
    output = Path(output_root)
    if not output.is_absolute():
        output = root / output
    manifest = Path(environment.get("STARVLA_ONEVL_MANIFEST", str(manifest_path)))
    if not manifest.is_absolute():
        manifest = root / manifest

    asset_plan = resolve_onevl_assets(repo_root=root, env=environment, output_root=output)
    artifacts = _artifact_paths(output)
    paths = _path_inputs(root, environment, asset_plan=asset_plan, artifacts=artifacts)
    requirements = _requirements(root, environment, manifest=manifest, asset_plan=asset_plan, artifacts=artifacts)
    ready = _ready(requirements)
    steps = _steps(
        root=root,
        paths=paths,
        env=environment,
        artifacts=artifacts,
        manifest=manifest,
        action_horizon=action_horizon,
        action_dim=action_dim,
        python=python,
    )
    return {
        "format": FORMAT_VERSION,
        "framework": "OneVLCompat",
        "upstream_framework": "OneVL",
        "repo_root": str(root),
        "output_root": str(output),
        "manifest_path": str(manifest),
        "ready": ready,
        "requirements": requirements,
        "public_assets": asset_plan,
        "artifacts": {key: str(value) for key, value in artifacts.items()},
        "steps": steps,
        "claim_boundary": "ready_to_run_not_evidence" if all(ready.values()) else "missing_inputs",
        "claim_note": (
            "This plan only makes the upstream-first OneVL reproduction path executable. "
            "Promotion still requires completed artifacts from the commands, especially "
            "a StarVLA-run official NAVSIM metric collected with artifact_origin=starvla_official_run."
        ),
    }


def write_onevl_reproduction_plan(plan: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    """Write the JSON plan plus a reviewable shell script."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "onevl_reproduction_plan.json"
    script_path = output / "run_onevl_reproduction.sh"
    json_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    script_path.write_text(_render_script(plan.get("steps", ())), encoding="utf-8")
    os.chmod(script_path, 0o755)
    return {"json_path": str(json_path), "script_path": str(script_path)}


def _path_inputs(
    root: Path,
    env: Mapping[str, str],
    *,
    asset_plan: Mapping[str, Any] | None = None,
    artifacts: Mapping[str, Path] | None = None,
) -> dict[str, Path | None]:
    navsim_ref_json = env.get("STARVLA_ONEVL_NAVSIM_REF_JSON", "") or _default_existing(root, DEFAULT_NAVSIM_REF_JSON)
    navsim_score_csv = env.get("STARVLA_ONEVL_NAVSIM_SCORE_CSV", "")
    if not navsim_score_csv and artifacts is not None and _can_build_default_navsim_eval(env, root):
        navsim_score_csv = str(artifacts["navsim_score_csv"])
    image_base_path = env.get("STARVLA_ONEVL_IMAGE_BASE_PATH", "")
    if not image_base_path and artifacts is not None and _image_source_root(root, env) is not None:
        image_base_path = str(artifacts["navsim_image_root"])
    return {
        "model_path": _optional_path(root, _input_or_asset_path(env, asset_plan, "STARVLA_ONEVL_MODEL_PATH")),
        "image_base_path": _optional_path(root, image_base_path),
        "test_set_path": _optional_path(
            root,
            env.get("STARVLA_ONEVL_TEST_SET_PATH", "") or _default_existing(root, DEFAULT_UPSTREAM_NAVSIM_TEST_JSON),
        ),
        "navsim_ref_json": _optional_path(root, navsim_ref_json),
        "navsim_score_csv": _optional_path(root, navsim_score_csv),
        "navsim_score_txt": _optional_path(root, env.get("STARVLA_ONEVL_NAVSIM_SCORE_TXT", "")),
        "navsim_token_map_csv": _optional_path(
            root,
            env.get("STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV", "") or _default_existing(root, DEFAULT_NAVSIM_TOKEN_MAP_CSV),
        ),
        "qwen_model_path": _optional_path(root, _input_or_asset_path(env, asset_plan, "STARVLA_ONEVL_QWEN3VL_4B")),
        "visual_aux_model_path": _optional_path(root, _input_or_asset_path(env, asset_plan, "STARVLA_ONEVL_VISUAL_AUX_DECODER")),
        "train_jsonl": _optional_path(root, env.get("STARVLA_ONEVL_TRAIN_JSONL", "")),
    }


def _input_or_asset_path(env: Mapping[str, str], asset_plan: Mapping[str, Any] | None, key: str) -> str:
    value = env.get(key, "")
    if value:
        return value
    if asset_plan is None:
        return ""
    asset = asset_entry_by_env(asset_plan, key)
    if asset is None:
        return ""
    return str(asset.get("local_path", ""))


def _default_existing(root: Path, relative_path: str) -> str:
    path = root / relative_path
    return str(path) if path.exists() else ""


def _optional_path(root: Path, raw: str) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else root / path


def _artifact_paths(output: Path) -> dict[str, Path]:
    return {
        "exported_test_set": output / "onevl_navsim_exported_test.json",
        "checkpoint_audit": output / "onevl_checkpoint_audit.json",
        "inference_preflight": output / "onevl_inference_preflight.json",
        "predictions": output / "onevl_navsim_predictions.json",
        "predictions_starvla": output / "onevl_navsim_predictions_starvla.json",
        "navsim_eval_input": output / "official_metrics" / "onevl_navsim_eval_input.json",
        "navsim_preflight": output / "official_metrics" / "onevl_navsim_preflight.json",
        "navsim_submission_pickle": output / "official_metrics" / "onevl_navsim_submission.pkl",
        "navsim_submission_report": output / "official_metrics" / "onevl_navsim_submission.json",
        "navsim_score_csv": output / "official_metrics" / "onevl_navsim_score.csv",
        "official_metric": output / "official_metrics" / "onevl_navsim.json",
        "navsim_image_root": output / "onevl_navsim_image_root",
        "navsim_image_root_report": output / "onevl_navsim_image_root.json",
        "training_output_root": output / "onevl_training",
        "training_recipe_dir": output / "onevl_training_recipe",
        "training_preflight": output / "onevl_training_recipe" / "onevl_training_preflight.json",
        "public_assets": output / "onevl_public_assets.json",
        "public_assets_env": output / "onevl_public_assets.env",
    }


def _requirements(
    root: Path,
    env: Mapping[str, str],
    *,
    manifest: Path,
    asset_plan: Mapping[str, Any] | None,
    artifacts: Mapping[str, Path],
) -> list[dict[str, Any]]:
    requirements: list[dict[str, Any]] = [
        {
            "env": "STARVLA_ONEVL_MANIFEST",
            "surface": "inference",
            "value": env.get("STARVLA_ONEVL_MANIFEST", str(manifest)),
            "status": "present" if manifest.exists() else "path_missing",
        }
    ]
    for key, surface in REQUIRED_INPUTS:
        value = env.get(key, "")
        asset = None if value else asset_entry_by_env(asset_plan or {}, key)
        source = ""
        if not value and asset is not None:
            value = str(asset.get("local_path", ""))
            source = "public_hf_asset"
        elif key == "STARVLA_ONEVL_IMAGE_BASE_PATH":
            image_source = _image_source_root(root, env)
            if image_source is not None:
                value = str(artifacts["navsim_image_root"])
                source = "onevl_navsim_image_root_shim"
        elif key == "STARVLA_ONEVL_NAVSIM_REF_JSON":
            default_ref = _default_existing(root, DEFAULT_NAVSIM_REF_JSON)
            if default_ref:
                value = default_ref
                source = "upstream_bundled_ref"
        elif key == "STARVLA_ONEVL_NAVSIM_SCORE_CSV" and _can_build_default_navsim_eval(env, root):
            value = str(artifacts["navsim_score_csv"])
            source = "will_generate_from_official_navsim_submission"
        path = _optional_path(root, value)
        if not value:
            status = "missing"
        elif (
            key == "STARVLA_ONEVL_NAVSIM_SCORE_CSV"
            and (env.get("STARVLA_ONEVL_NAVSIM_EVAL_COMMAND", "").strip() or _can_build_default_navsim_eval(env, root))
        ):
            status = "will_generate" if path is not None and not path.exists() else "present"
        elif key == "STARVLA_ONEVL_IMAGE_BASE_PATH" and source == "onevl_navsim_image_root_shim":
            status = "will_generate" if path is not None and not path.exists() else "present"
        elif path is not None and path.exists():
            status = "present"
        elif asset is not None and asset.get("status") == DOWNLOADABLE_REQUIREMENT_STATUS:
            status = DOWNLOADABLE_REQUIREMENT_STATUS
        else:
            status = "path_missing"
        requirement = {"env": key, "surface": surface, "value": value, "status": status}
        if source:
            requirement["source"] = source
        if asset is not None:
            requirement.update(
                {
                    "source": "public_hf_asset",
                    "asset_name": asset.get("name"),
                    "model_id": asset.get("model_id"),
                    "download_command": asset.get("download_command"),
                }
            )
        requirements.append(requirement)
    score_txt = env.get("STARVLA_ONEVL_NAVSIM_SCORE_TXT", "")
    if score_txt:
        score_path = _optional_path(root, score_txt)
        requirements.append(
            {
                "env": "STARVLA_ONEVL_NAVSIM_SCORE_TXT",
                "surface": "official_metric_optional_txt",
                "value": score_txt,
                "status": "present" if score_path is not None and score_path.exists() else "path_missing",
            }
        )
    token_map = env.get("STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV", "") or _default_existing(root, DEFAULT_NAVSIM_TOKEN_MAP_CSV)
    if token_map:
        token_map_path = _optional_path(root, token_map)
        requirements.append(
            {
                "env": "STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV",
                "surface": "official_metric_token_map",
                "value": token_map,
                "status": "present" if token_map_path is not None and token_map_path.exists() else "path_missing",
                "source": "upstream_bundled_metric_token_map" if not env.get("STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV", "") else "env",
            }
        )
    return requirements


def _can_build_default_navsim_eval(env: Mapping[str, str], root: Path) -> bool:
    devkit = _optional_path(root, env.get("NAVSIM_DEVKIT_ROOT", ""))
    metric_cache = _optional_path(root, env.get("NAVSIM_METRIC_CACHE", ""))
    token_map = _optional_path(
        root,
        env.get("STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV", "") or _default_existing(root, DEFAULT_NAVSIM_TOKEN_MAP_CSV),
    )
    entrypoint = devkit / "navsim" / "planning" / "script" / "run_pdm_score_from_submission.py" if devkit else None
    return bool(
        devkit
        and metric_cache
        and metric_cache.exists()
        and token_map
        and token_map.exists()
        and entrypoint
        and entrypoint.exists()
    )


def _image_source_root(root: Path, env: Mapping[str, str]) -> Path | None:
    raw = env.get("STARVLA_ONEVL_NAVSIM_SOURCE_ROOT", "") or env.get("DWC_OPENSCENE_ROOT", "")
    if not raw:
        return None
    path = _optional_path(root, raw)
    if path is None:
        return None
    return path if path.exists() else None


def _ready(requirements: Sequence[Mapping[str, Any]]) -> dict[str, bool]:
    by_surface: dict[str, list[Mapping[str, Any]]] = {"inference": [], "training": [], "official_metric": []}
    for requirement in requirements:
        surface = str(requirement.get("surface", ""))
        if surface in by_surface:
            by_surface[surface].append(requirement)
    return {
        surface: bool(items)
        and all(item.get("status") in {"present", "will_generate", DOWNLOADABLE_REQUIREMENT_STATUS} for item in items)
        for surface, items in by_surface.items()
    }


def _steps(
    *,
    root: Path,
    paths: Mapping[str, Path | None],
    env: Mapping[str, str],
    artifacts: Mapping[str, Path],
    manifest: Path,
    action_horizon: int,
    action_dim: int,
    python: str,
) -> list[dict[str, str]]:
    model = _required_path(paths, "model_path")
    image_base = _required_path(paths, "image_base_path")
    test_set = str(paths.get("test_set_path") or artifacts["exported_test_set"])
    navsim_ref = _required_path(paths, "navsim_ref_json")
    score_csv = _required_path(paths, "navsim_score_csv")
    token_map_csv = paths.get("navsim_token_map_csv")
    qwen = _required_path(paths, "qwen_model_path")
    visual_aux = _required_path(paths, "visual_aux_model_path")
    train_jsonl = _required_path(paths, "train_jsonl")
    score_txt = paths.get("navsim_score_txt")
    float_head_only = _truthy_env(env, "STARVLA_ONEVL_FLOAT_HEAD_ONLY", default=True)
    visual_decoder_explain = _truthy_env(env, "STARVLA_ONEVL_VISUAL_DECODER_EXPLAIN", default=False)
    use_run_infer = _truthy_env(env, "STARVLA_ONEVL_USE_RUN_INFER", default=False)

    collect_metric = [
        python,
        "-m",
        "starVLA.tools.collect_onevl_navsim_metric",
        str(score_csv),
        "--predictions-json",
        str(artifacts["predictions"]),
        "--eval-json",
        str(artifacts["navsim_eval_input"]),
        "--artifact-origin",
        "starvla_official_run",
        "--output",
        str(artifacts["official_metric"]),
    ]
    if score_txt is not None:
        collect_metric[4:4] = ["--score-txt", str(score_txt)]

    preflight_command = [
        python,
        "-m",
        "starVLA.tools.onevl_upstream_inference",
        "preflight",
        "--repo-root",
        str(root),
        "--model-path",
        str(model),
        "--manifest",
        str(manifest),
        "--image-base-path",
        str(image_base),
        "--navsim-ref-json",
        str(navsim_ref),
        "--python",
        python,
        "--action-horizon",
        str(action_horizon),
        "--action-dim",
        str(action_dim),
        "--output-json",
        str(artifacts["inference_preflight"]),
    ]
    if paths.get("test_set_path") is not None:
        insert_at = preflight_command.index("--python")
        preflight_command[insert_at:insert_at] = ["--test-set-path", test_set]

    steps = [
        _step(
            "resolve_public_assets",
            "Download or export public OneVL checkpoint assets into deterministic StarVLA-managed paths.",
            [
                python,
                "-m",
                "starVLA.tools.resolve_onevl_assets",
                "--repo-root",
                str(root),
                "--output-root",
                str(artifacts["exported_test_set"].parent),
                "--check-remote",
                "--remote-timeout-sec",
                "30",
                "--download",
                "--output-json",
                str(artifacts["public_assets"]),
                "--export-env",
                str(artifacts["public_assets_env"]),
            ],
        ),
    ]
    image_source = _image_source_root(root, env)
    if not env.get("STARVLA_ONEVL_IMAGE_BASE_PATH", "") and image_source is not None:
        steps.append(
            _step(
                "prepare_onevl_navsim_image_root",
                "Create a symlink image-root shim matching upstream OneVL NAVSIM image paths.",
                [
                    python,
                    "-m",
                    "starVLA.tools.prepare_onevl_navsim_image_root",
                    "--source-root",
                    str(image_source),
                    "--output-root",
                    str(artifacts["navsim_image_root"]),
                    "--overwrite",
                    "--output-json",
                    str(artifacts["navsim_image_root_report"]),
                ],
            )
        )
    upstream_inference_step = (
        {
            "name": "upstream_inference",
            "description": "Run upstream third_party/onevl multi-GPU inference through run_infer.sh.",
            "command": _env_command(
                {
                    "MODEL_PATH": str(model),
                    "TEST_SET_PATH": test_set,
                    "IMAGE_BASE_PATH": str(image_base),
                    "OUTPUT_PATH": str(artifacts["predictions"]),
                    "ANSWER_PREFIX": "[",
                    "PREFIX_K": "0",
                    "FLOAT_HEAD_TYPE": "mlp",
                    "FLOAT_HEAD_OUTPUT_DIM": "24",
                    "FLOAT_HEAD_ONLY": "true" if float_head_only else "false",
                    "VISUAL_DECODER_EXPLAIN": "true" if visual_decoder_explain else "false",
                    "VISUAL_AUX_VISUAL_CONDITION": "true",
                    "C_THOUGHT_VISUAL": "4",
                    "MAX_VISUAL_TOKENS": "2560",
                },
                ["bash", str(root / "third_party" / "onevl" / "run_infer.sh")],
            ),
        }
        if use_run_infer
        else _step(
            "upstream_inference",
            "Run upstream third_party/onevl inference exactly through the StarVLA-managed command chain.",
            [
                python,
                str(root / "third_party" / "onevl" / "infer_onevl.py"),
                "--model_path",
                str(model),
                "--test_set_path",
                test_set,
                "--image_base_path",
                str(image_base),
                "--output_path",
                str(artifacts["predictions"]),
                "--device",
                "${STARVLA_ONEVL_DEVICE:-cuda:0}",
                "--num_latent",
                "2",
                "--num_latent_vis",
                "4",
                "--max_new_tokens",
                "1024",
                "--answer_prefix",
                "[",
                "--prefix_k",
                "0",
                "--float_head_type",
                "mlp",
                "--float_head_output_dim",
                "24",
            ]
            + (["--float_head_only"] if float_head_only else [])
            + (
                [
                    "--visual_decoder_explain",
                    "--c_thought_visual",
                    "4",
                    "--max_visual_tokens",
                    "2560",
                    "--visual_aux_visual_condition",
                ]
                if visual_decoder_explain
                else []
            ),
        )
    )

    steps.extend(
        [
            _step(
            "check_onevl_inference_inputs",
            "Preflight upstream OneVL inference source, manifest, images, checkpoint path, NAVSIM reference, and imports.",
            preflight_command,
            ),
            _step(
            "export_starvla_manifest",
            "Export the StarVLA canonical manifest into the upstream OneVL inference-set format for review.",
            [
                python,
                "-m",
                "starVLA.tools.onevl_upstream_inference",
                "export-set",
                "--manifest",
                str(manifest),
                "--output",
                str(artifacts["exported_test_set"]),
                "--image-base-path",
                str(image_base),
                "--action-horizon",
                str(action_horizon),
                "--action-dim",
                str(action_dim),
                "--overwrite",
            ],
            ),
            _step(
            "checkpoint_audit",
            "Validate released OneVL checkpoint key prefixes before launching parity inference.",
            [
                python,
                "-m",
                "starVLA.tools.audit_onevl_checkpoint",
                str(model),
                "--require-float-head",
                "--require-language-aux",
                "--require-visual-aux",
                "--output",
                str(artifacts["checkpoint_audit"]),
            ],
            ),
            upstream_inference_step,
            _step(
            "convert_predictions",
            "Normalize upstream OneVL predictions back into StarVLA evidence JSON.",
            [
                python,
                "-m",
                "starVLA.tools.onevl_upstream_inference",
                "convert-predictions",
                "--input",
                str(artifacts["predictions"]),
                "--output",
                str(artifacts["predictions_starvla"]),
                "--action-dim",
                str(action_dim),
            ],
            ),
            _step(
            "convert_navsim_eval",
            "Convert OneVL predictions into the NAVSIM evaluator reference shape.",
            [
                python,
                "-m",
                "starVLA.tools.onevl_upstream_inference",
                "convert-navsim-eval",
                "--input",
                str(artifacts["predictions"]),
                "--ref",
                str(navsim_ref),
                "--output",
                str(artifacts["navsim_eval_input"]),
                "--action-dim",
                str(action_dim),
            ],
            ),
        ]
    )
    default_eval_command = _default_navsim_eval_command(
        env,
        root=root,
        artifacts=artifacts,
        score_csv=score_csv,
    )
    if default_eval_command and token_map_csv is not None:
        devkit = _required_path(
            {"navsim_devkit_root": _optional_path(root, env.get("NAVSIM_DEVKIT_ROOT", ""))},
            "navsim_devkit_root",
        )
        metric_cache = _required_path(
            {"navsim_metric_cache": _optional_path(root, env.get("NAVSIM_METRIC_CACHE", ""))},
            "navsim_metric_cache",
        )
        eval_python = env.get("NAVSIM_EVAL_PYTHON", "python")
        steps.append(
            _step(
                "check_navsim_official_eval",
                "Preflight official NAVSIM evaluator imports, metric cache, token map, and generated eval JSON.",
                [
                    python,
                    "-m",
                    "starVLA.tools.onevl_navsim_submission",
                    "--preflight",
                    "--eval-json",
                    str(artifacts["navsim_eval_input"]),
                    "--token-map-csv",
                    str(token_map_csv),
                    "--navsim-devkit-root",
                    devkit,
                    "--navsim-metric-cache",
                    metric_cache,
                    "--navsim-eval-python",
                    eval_python,
                    "--output-json",
                    str(artifacts["navsim_preflight"]),
                ],
            )
        )
        steps.append(
            _step(
                "build_navsim_submission",
                "Convert OneVL NAVSIM eval JSON into the official NAVSIM submission.pkl format.",
                [
                    eval_python,
                    "-m",
                    "starVLA.tools.onevl_navsim_submission",
                    "--eval-json",
                    str(artifacts["navsim_eval_input"]),
                    "--token-map-csv",
                    str(token_map_csv),
                    "--navsim-devkit-root",
                    devkit,
                    "--output-pickle",
                    str(artifacts["navsim_submission_pickle"]),
                    "--output-json",
                    str(artifacts["navsim_submission_report"]),
                ],
            )
        )
    eval_command = _render_eval_command(
        env.get("STARVLA_ONEVL_NAVSIM_EVAL_COMMAND", "") or default_eval_command,
        artifacts=artifacts,
        score_csv=score_csv,
        score_txt=score_txt,
    )
    if eval_command:
        steps.append(
            {
                "name": "run_navsim_official_eval",
                "description": "Run the caller-provided official NAVSIM evaluator command.",
                "command": eval_command,
            }
        )
    steps.extend(
        [
            _step(
                "collect_official_metric",
                "Collect a StarVLA-run official NAVSIM metric artifact.",
                collect_metric,
            ),
            _step(
                "check_onevl_training_inputs",
                "Preflight upstream OneVL ms-swift training source, data JSONL, model paths, and swift command.",
                [
                    python,
                    "-m",
                    "starVLA.tools.onevl_training_recipe",
                    "--preflight-only",
                    "--repo-root",
                    str(root),
                    "--training-root",
                    str(root / "third_party" / "onevl_training"),
                    "--qwen-model-path",
                    str(qwen),
                    "--visual-aux-model-path",
                    str(visual_aux),
                    "--dataset-path",
                    str(train_jsonl),
                    "--swift-bin",
                    env.get("STARVLA_ONEVL_SWIFT_BIN", "swift"),
                    "--output-json",
                    str(artifacts["training_preflight"]),
                ],
            ),
            _step(
                "generate_training_recipe",
                "Generate upstream-aligned three-stage ms-swift training scripts.",
                [
                    python,
                    "-m",
                    "starVLA.tools.onevl_training_recipe",
                    "--qwen-model-path",
                    str(qwen),
                    "--visual-aux-model-path",
                    str(visual_aux),
                    "--dataset-path",
                    str(train_jsonl),
                    "--output-root",
                    str(artifacts["training_output_root"]),
                    "--recipe-output-dir",
                    str(artifacts["training_recipe_dir"]),
                "--pythonpath-prefix",
                "third_party/onevl_training",
                "--swift-bin",
                env.get("STARVLA_ONEVL_SWIFT_BIN", "swift"),
            ],
            ),
        ]
    )
    return steps


def _default_navsim_eval_command(
    env: Mapping[str, str],
    *,
    root: Path,
    artifacts: Mapping[str, Path],
    score_csv: str,
) -> str:
    if not _can_build_default_navsim_eval(env, root):
        return ""
    devkit = _optional_path(root, env.get("NAVSIM_DEVKIT_ROOT", "")) or Path("${NAVSIM_DEVKIT_ROOT:?missing}")
    metric_cache = _optional_path(root, env.get("NAVSIM_METRIC_CACHE", "")) or Path("${NAVSIM_METRIC_CACHE:?missing}")
    eval_python = env.get("NAVSIM_EVAL_PYTHON", "python")
    output_dir = artifacts["navsim_eval_input"].parent
    entrypoint = devkit / "navsim" / "planning" / "script" / "run_pdm_score_from_submission.py"
    parts = [
        f"mkdir -p {shlex.quote(str(output_dir))}",
        (
            f"cd {shlex.quote(str(devkit))} && "
            f"NAVSIM_DEVKIT_ROOT={shlex.quote(str(devkit))} "
            f"PYTHONPATH={shlex.quote(str(devkit))}:${{{{PYTHONPATH:-}}}} "
            f"{shlex.quote(str(eval_python))} {shlex.quote(str(entrypoint))} "
            f"submission_file_path={shlex.quote(str(artifacts['navsim_submission_pickle']))} "
            f"metric_cache_path={shlex.quote(str(metric_cache))} "
            f"output_dir={shlex.quote(str(output_dir))}"
        ),
        f"latest_csv=$(ls -t {shlex.quote(str(output_dir))}/*.csv | head -1)",
        f"cp \"$latest_csv\" {shlex.quote(score_csv)}",
    ]
    return " && ".join(parts)


def _render_eval_command(
    template: str,
    *,
    artifacts: Mapping[str, Path],
    score_csv: str,
    score_txt: Path | None,
) -> str:
    if not template.strip():
        return ""
    return template.format(
        navsim_eval_input=str(artifacts["navsim_eval_input"]),
        navsim_submission_pickle=str(artifacts["navsim_submission_pickle"]),
        predictions=str(artifacts["predictions"]),
        score_csv=score_csv,
        score_txt=str(score_txt) if score_txt is not None else "",
        output_dir=str(artifacts["navsim_eval_input"].parent),
    )


def _truthy_env(env: Mapping[str, str], key: str, *, default: bool) -> bool:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _required_path(paths: Mapping[str, Path | None], key: str) -> str:
    value = paths.get(key)
    return str(value) if value is not None else f"${{{_env_name_for_key(key)}:?missing}}"


def _env_name_for_key(key: str) -> str:
    return {
        "model_path": "STARVLA_ONEVL_MODEL_PATH",
        "image_base_path": "STARVLA_ONEVL_IMAGE_BASE_PATH",
        "navsim_ref_json": "STARVLA_ONEVL_NAVSIM_REF_JSON",
        "navsim_score_csv": "STARVLA_ONEVL_NAVSIM_SCORE_CSV",
        "navsim_token_map_csv": "STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV",
        "navsim_devkit_root": "NAVSIM_DEVKIT_ROOT",
        "navsim_metric_cache": "NAVSIM_METRIC_CACHE",
        "qwen_model_path": "STARVLA_ONEVL_QWEN3VL_4B",
        "visual_aux_model_path": "STARVLA_ONEVL_VISUAL_AUX_DECODER",
        "train_jsonl": "STARVLA_ONEVL_TRAIN_JSONL",
    }[key]


def _step(name: str, description: str, argv: Sequence[str]) -> dict[str, str]:
    return {"name": name, "description": description, "command": _shell_join([str(item) for item in argv])}


def _shell_join(argv: Sequence[str]) -> str:
    return " ".join(_shell_quote(arg) for arg in argv)


def _env_command(env: Mapping[str, str], argv: Sequence[str]) -> str:
    prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
    return f"{prefix} {_shell_join([str(item) for item in argv])}"


def _shell_quote(arg: str) -> str:
    if arg.startswith("${") and arg.endswith("}"):
        return arg
    return shlex.quote(arg)


def _render_script(steps: Any) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Generated by starVLA.tools.onevl_reproduction_runner.",
        "# Review paths and environment before running on a GPU/DLC worker.",
        "",
    ]
    if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            lines.append(f"# {step.get('name', 'step')}: {step.get('description', '')}")
            lines.append(str(step.get("command", "")))
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a OneVL reproduction command plan.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest-path", default=DEFAULT_MANIFEST)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--action-dim", type=int, default=3)
    parser.add_argument("--python", default="python3")
    parser.add_argument("--output-dir", default="outputs/starvla_drive/onevl_reproduction_plan")
    args = parser.parse_args(argv)

    plan = build_onevl_reproduction_plan(
        repo_root=args.repo_root,
        output_root=args.output_root,
        manifest_path=args.manifest_path,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        python=args.python,
    )
    written = write_onevl_reproduction_plan(plan, args.output_dir)
    print(json.dumps({"format": FORMAT_VERSION, **written}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

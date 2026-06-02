"""Typed recipes for upstream nuScenes driving reproductions.

These recipes are not StarVLA-native model implementations. They are the
reviewable boundary between StarVLA launchers/evidence tooling and released
upstream code checked out under ``third_party``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class MetricGate:
    """A one-sided metric gate for diagnostic reproduction evidence."""

    metric: str
    max_value: float

    def evaluate(self, metrics: Mapping[str, float]) -> bool:
        """Return whether ``metrics`` passes this gate."""

        value = metrics[self.metric]
        return math.isfinite(value) and value <= self.max_value


@dataclass(frozen=True)
class UpstreamFile:
    """One required file or directory in a released upstream checkout."""

    kind: str
    relative_path: str


@dataclass(frozen=True)
class UpstreamArtifact:
    """One downloadable upstream artifact used by a reproduction recipe."""

    name: str
    repo_id: str
    repo_type: str
    filename: str
    size_bytes: int
    sha256: str
    purpose: str
    training_evidence_allowed: bool


@dataclass(frozen=True)
class UpstreamNuscenesRecipe:
    """Structured contract for one upstream nuScenes reproduction."""

    algorithm: str
    framework_name: str
    upstream_root: str
    upstream_repo_url: str
    config_path: str
    train_entrypoint: str
    eval_entrypoint: str
    metric_entrypoint: str
    metric_keys: tuple[str, ...]
    required_files: tuple[UpstreamFile, ...]
    artifacts: tuple[UpstreamArtifact, ...]
    overfit_metric_gates: tuple[MetricGate, ...]

    def required_paths(self, root: str | Path = ".") -> tuple[Path, ...]:
        """Return all required local paths under ``root``."""

        root_path = Path(root)
        return tuple(root_path / self.upstream_root / item.relative_path for item in self.required_files)

    def missing_paths(self, root: str | Path = ".") -> tuple[Path, ...]:
        """Return required paths that are absent under ``root``."""

        return tuple(path for path in self.required_paths(root) if not path.exists())

    def parse_metric_text(self, text: str) -> dict[str, float]:
        """Parse upstream planning metrics from ``eval_planning_pkl.py`` text."""

        metrics: dict[str, float] = {}
        for key in self.metric_keys:
            match = re.search(rf"^{re.escape(key)}:\s*([^\n]+)", text, re.MULTILINE)
            if not match:
                raise ValueError(f"missing metric {key}")
            value = float(match.group(1))
            if not math.isfinite(value):
                raise ValueError(f"non-finite metric {key}={value}")
            metrics[key] = value
        return metrics

    def evaluate_metric_gates(
        self,
        metrics: Mapping[str, float],
        gates: tuple[MetricGate, ...] | None = None,
    ) -> dict[str, bool]:
        """Evaluate diagnostic gates by metric name."""

        active_gates = self.overfit_metric_gates if gates is None else gates
        return {gate.metric: gate.evaluate(metrics) for gate in active_gates}

    def artifact(self, name: str) -> UpstreamArtifact:
        """Return a named upstream artifact."""

        for artifact in self.artifacts:
            if artifact.name == name:
                return artifact
        raise KeyError(name)

    def claim_boundary(self, phase: str) -> str:
        """Return the public evidence boundary for a launcher phase."""

        if phase == "train":
            return (
                "This launches upstream ColaVLA training code on nuScenes. It checks for released "
                "upstream recipe artifacts and rejects final ColaVLA checkpoints. A submitted or "
                "running job is not a paper metric claim until the upstream evaluation artifact is produced."
            )
        if phase == "overfit":
            return (
                "This launches upstream ColaVLA on a tiny nuScenes train=eval subset to prove the "
                "planning head, data target, and evaluator can memorize before more full-scale "
                "training. It is a diagnostic overfit gate, not a benchmark or SOTA claim."
            )
        if phase == "eval":
            return (
                "This launches upstream ColaVLA open-loop planning evaluation for a StarVLA-trained "
                "checkpoint using the released tools/test.py --format-only plus eval_planning_pkl.py "
                "protocol. It performs no training and rejects released final ColaVLA checkpoints."
            )
        if phase == "released_checkpoint_eval":
            return (
                "This launches upstream ColaVLA open-loop planning evaluation for an explicitly "
                "provided released checkpoint to validate the evaluator and L2 metric protocol. "
                "It performs no training and must not be reported as StarVLA training evidence."
            )
        raise ValueError(f"unsupported ColaVLA recipe phase: {phase}")


COLAVLA_NUSCENES_RECIPE = UpstreamNuscenesRecipe(
    algorithm="colavla",
    framework_name="ColaVLACompat",
    upstream_root="third_party/colavla",
    upstream_repo_url="https://github.com/pqh22/ColaVLA",
    config_path="projects/configs/colavla_epoch10_msarplv2_ms6_seqformer_wckpt_fullcontext_regw80_pretraintraj_globalreason_top3pred.py",
    train_entrypoint="tools/train.py",
    eval_entrypoint="tools/test.py",
    metric_entrypoint="evaluation/eval_planning_pkl.py",
    metric_keys=("mean_l2", "l2_1s", "l2_2s", "l2_3s"),
    required_files=(
        UpstreamFile("train_entrypoint", "tools/train.py"),
        UpstreamFile("eval_entrypoint", "tools/test.py"),
        UpstreamFile("metric_entrypoint", "evaluation/eval_planning_pkl.py"),
        UpstreamFile("config", "projects/configs/colavla_epoch10_msarplv2_ms6_seqformer_wckpt_fullcontext_regw80_pretraintraj_globalreason_top3pred.py"),
        UpstreamFile("mmdet3d_plugin", "projects/mmdet3d_plugin/__init__.py"),
        UpstreamFile("openlane_plugin", "OpenLane-V2/openlanev2/__init__.py"),
    ),
    artifacts=(
        UpstreamArtifact(
            name="colavla_released_checkpoint",
            repo_id="pqh22/ColaVLA",
            repo_type="dataset",
            filename="final_weights/colavla_iter8790.pth",
            size_bytes=22149549158,
            sha256="a5e6cf6f16d024225538ccf21e13c66fdfaee3e37d4cc483efe1b9424cfcc315",
            purpose="released checkpoint for evaluator/L2 sanity only",
            training_evidence_allowed=False,
        ),
        UpstreamArtifact(
            name="merge_trajproj_pretrain",
            repo_id="pqh22/ColaVLA",
            repo_type="dataset",
            filename="pretrain_weights/merge_trajproj.pth",
            size_bytes=4350063346,
            sha256="8dcc54e5884c19a6ccca30747961bf734bce196195f0346ef812e626d5519264",
            purpose="released initialization artifact required by the upstream training recipe",
            training_evidence_allowed=True,
        ),
    ),
    overfit_metric_gates=(
        MetricGate("mean_l2", 1.5),
        MetricGate("l2_3s", 2.0),
    ),
)


__all__ = [
    "COLAVLA_NUSCENES_RECIPE",
    "MetricGate",
    "UpstreamArtifact",
    "UpstreamFile",
    "UpstreamNuscenesRecipe",
]

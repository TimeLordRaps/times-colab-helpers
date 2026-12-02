"""Independent V6 strict-quality curation; immutable V5 is an evidence source.

The five raw visual axes remain the original judge observations. V6 registers a
task-only importance estimator and an exact, strictly greater than 90 weighted
mean before replaying those observations. An old >=70 admission is never a V6
admission. Official splits and duplicate components are retained. Every eligible
training representative receives a reference outcome; previews are audit data,
not an early-stop filter. No source archive or old campaign state is modified.

No GPU model, network client, or Hub mutation is initialized at import time.
Persistence is supplied by the caller's verified child-campaign store.
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any, Mapping


SCHEMA = "rl43d-v6-strict-importance-curation.v1"
AXES = ("prompt_adherence", "geometry", "spatial_coherence", "materials_lighting", "composition")
OLD_CAMPAIGN = "940d7e73054926d2a7fe653e8920084897ea81d3da96c07cbe18e6ce1460c1d6"
PREVIOUS_HOLDOUT_IDS = frozenset(("scene_5a06835ca07d168f555e", "scene_9218e26a745357b7b07e",
    "scene_b097535945451ab7b419", "scene_00301ec4a5ad9683d035"))

# Integer importance points make the comparison exact and the estimator easy to
# inspect. Features depend only on the prompt and original object requirements.
# Complexity labels, source HTML, images, grades, and model outputs are excluded.
IMPORTANCE_RULES = {
    "method": "preregistered_deterministic_task_requirement_heuristic",
    "version": "task-importance-v1",
    "base_points": dict(zip(AXES, (4, 2, 2, 1, 1))),
    "maximum_points": dict(zip(AXES, (6, 4, 4, 4, 4))),
    "feature_groups": {
        "geometry": [r"\b(curv\w*|sphere\w*|cylind\w*|cone\w*|torus|mesh\w*|polygon\w*|organic)\b",
            r"\b(intricate|detail\w*|sculpt\w*|extrud\w*|bevel\w*|complex shapes?|voxel\w*)\b"],
        "spatial_coherence": [r"\b(above|below|behind|beside|between|inside|outside|under|overlap\w*|surround\w*)\b",
            r"\b(align\w*|arrang\w*|symmetr\w*|spacing|distance|intersect\w*|connect\w*|stack\w*)\b"],
        "materials_lighting": [r"\b(material\w*|texture\w*|metal\w*|glass|wood\w*|rough\w*|reflect\w*)\b",
            r"\b(light\w*|shadow\w*|glow\w*|emissi\w*|illuminat\w*|sun\w*)\b",
            r"\b(colou?r\w*|red|green|blue|yellow|orange|purple|pink|white|black|transparent|translucent)\b"],
        "composition": [r"\b(camera\w*|perspective|isometric|view\w*|close.up|wide.angle|top.down)\b",
            r"\b(composition|fram\w*|focal|focus\w*|center\w*|centre\w*|foreground|background)\b",
            r"\b(visible|readable|silhouette|contrast\w*|aesthetic\w*|balanced)\b"],
    },
    "adherence_points": "base 4 + one if >=2 explicit expected_objects + one if >=4",
    "feature_points": "one point per matched feature group, capped by axis maximum",
    "normalization": "positive integer axis points divided by their sum",
    "excluded_inputs": ["reference_html", "reasoning_content", "level", "domain", "voxel",
        "images", "judge_scores", "prior_admissions", "student_outputs"],
    "interpretation": "Transparent bounded task-dependent importance estimate; not human-chosen or learned weights.",
    "limitations": "Lexical requirement cues are a preregistered heuristic, not a validated semantic parser; paraphrases and non-English requirements may be missed.",
}


def digest(value):
    if isinstance(value, Path):
        result = hashlib.sha256()
        with value.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                result.update(block)
        return result.hexdigest()
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".new")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    return path


def source_key(task):
    return str(task["source_split"]) + ":" + str(task["source_id"])


def _number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(name + " must be numeric.")
    result = Decimal(str(value))
    if not result.is_finite() or not Decimal(str(low)) <= result <= Decimal(str(high)):
        raise ValueError(name + " must be finite and in range.")
    return result


@dataclass(frozen=True)
class QualityPolicy:
    threshold: str = "90"
    comparison: str = "strictly_greater_than"
    minimum_prompt_adherence: str = "7"
    minimum_confidence: str = "0.6"
    require_no_severe_defects: bool = True
    require_executed_reference: bool = True

    def __post_init__(self):
        if self.threshold != "90" or self.comparison != "strictly_greater_than":
            raise ValueError("V6 requires the user's strict quality >90 rule; it cannot be relaxed.")
        if self.minimum_prompt_adherence != "7" or self.minimum_confidence != "0.6":
            raise ValueError("The existing adherence/confidence safeguards are retained exactly.")
        if self.require_no_severe_defects is not True or self.require_executed_reference is not True:
            raise ValueError("V6 requires defect-free judgments and verified executed references.")

    def to_dict(self):
        return {"schema": SCHEMA, **asdict(self), "quality_scale": [0, 100],
            "formula": "10 * sum(axis_score_0_to_10 * task_importance_points) / sum(task_importance_points)",
            "comparison_performed_before_rounding": True, "exact_boundary_90_rejected": True,
            "unknown_imputed_as_zero": False, "complexity_changes_threshold": False,
            "importance_estimator": copy.deepcopy(IMPORTANCE_RULES)}


def estimate_importance(task):
    """Access requirement fields only; no target/judgment/image dependency."""
    prompt = task.get("prompt_text", "")
    objects = task.get("expected_objects", [])
    if not isinstance(prompt, str) or not isinstance(objects, list) or any(not isinstance(x, str) for x in objects):
        raise ValueError("Importance estimation requires a text prompt and a list of explicit object requirements.")
    source = {"prompt_text": prompt, "expected_objects": objects}
    points = dict(IMPORTANCE_RULES["base_points"])
    distinct = len({x.strip().casefold() for x in objects if x.strip()})
    points["prompt_adherence"] += int(distinct >= 2) + int(distinct >= 4)
    text = prompt.casefold() + "\n" + "\n".join(x.casefold() for x in objects)
    matches = {}
    for axis, groups in IMPORTANCE_RULES["feature_groups"].items():
        hits = [index for index, expression in enumerate(groups) if re.search(expression, text)]
        matches[axis] = hits
        points[axis] = min(IMPORTANCE_RULES["maximum_points"][axis], points[axis] + len(hits))
    result = {"method": IMPORTANCE_RULES["method"], "estimator_sha256": digest(IMPORTANCE_RULES),
        "requirement_sha256": digest(source), "points": points, "total_points": sum(points.values()),
        "matched_feature_groups": matches, "explicit_distinct_expected_objects": distinct,
        "outputs_or_quality_scores_consulted": False}
    result["importance_sha256"] = digest(result)
    return result


def _payload(score):
    if not isinstance(score, Mapping) or score.get("valid") is not True:
        raise ValueError("A valid raw five-axis assessment is required.")
    raw = score
    for key in ("rubric", "parsed", "payload", "judgment"):
        if isinstance(score.get(key), Mapping) and "axes" in score[key]:
            raw = score[key]
            break
    axes = raw.get("axes")
    if not isinstance(axes, Mapping) or set(axes) != set(AXES):
        raise ValueError("The exact five raw visual axes are required.")
    values = {axis: _number(axes[axis], 0, 10, axis) for axis in AXES}
    confidence = _number(raw.get("confidence"), 0, 1, "confidence")
    defects = raw.get("severe_defects")
    if not isinstance(defects, list) or any(not isinstance(x, str) or not x.strip() for x in defects):
        raise ValueError("Severe defects must be an explicit list.")
    for key in ("visible_evidence", "temporal_observation"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError("Raw judgment lacks " + key + ".")
    return values, confidence, defects, raw


def assess_quality(score, importance, policy=None, *, render=None, require_execution=True):
    """Exact strict boundary; rendered evidence is separately hash-verified."""
    policy = policy or QualityPolicy()
    points = importance.get("points") if isinstance(importance, Mapping) else None
    if (not isinstance(points, Mapping) or set(points) != set(AXES)
            or any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 6 for v in points.values())):
        raise ValueError("Task importance must contain five bounded positive integer weights.")
    result = {"accepted": False, "status": "unknown", "quality_100": None,
        "policy_sha256": digest(policy.to_dict()), "importance_sha256": importance["importance_sha256"],
        "importance_points": dict(points), "thresholds": asdict(policy),
        "quality_formula": policy.to_dict()["formula"], "fresh_render_verified": False,
        "quality_100_is_weighted": True, "unknown_imputed_as_zero": False}
    try:
        axes, confidence, defects, raw = _payload(score)
    except (ValueError, TypeError, KeyError) as exc:
        result.update(reason="invalid_or_missing_judgment", detail=str(exc))
    else:
        numerator = Decimal(10) * sum(axes[axis] * points[axis] for axis in AXES)
        denominator = sum(points.values())
        weighted = numerator / denominator
        reasons = []
        # Compare cross-products rather than a rounded display value.
        if numerator <= Decimal(policy.threshold) * denominator:
            reasons.append("weighted_quality_not_strictly_above_90")
        if axes["prompt_adherence"] < Decimal(policy.minimum_prompt_adherence):
            reasons.append("prompt_adherence_below_threshold")
        if confidence < Decimal(policy.minimum_confidence):
            reasons.append("judge_confidence_below_threshold")
        if defects:
            reasons.append("severe_defects_observed")
        result.update(accepted=not reasons, status="rejected" if reasons else "accepted",
            reason=reasons[0] if reasons else "strict_weighted_quality_passed", reasons=reasons,
            quality_100=float(weighted), quality_100_decimal=str(weighted),
            weighted_numerator_decimal=str(numerator), weight_denominator=denominator,
            unweighted_quality_100=float(sum(axes.values()) * 2),
            raw_axes={axis: float(value) for axis, value in axes.items()}, confidence=float(confidence),
            severe_defects=list(defects), visible_evidence=raw["visible_evidence"],
            temporal_observation=raw["temporal_observation"])
    if require_execution:
        if not isinstance(render, Mapping) or render.get("success") is not True or render.get("status") != "ok":
            program_error = isinstance(render, Mapping) and render.get("status") == "program_error"
            result.update(accepted=False, status="rejected" if program_error else "unknown",
                reason="observed_program_error" if program_error else "executed_reference_not_verified")
        else:
            result["fresh_render_verified"] = True
    else:
        result["preview_only_not_training_admission"] = True
    return result


class CheckedArtifacts:
    """Small child-store reader; optional parent reader may hydrate lazily."""
    def __init__(self, store, output):
        self.store, self.output = store, Path(output).resolve()

    def relative(self, path):
        path = Path(path)
        if not path.is_absolute():
            path = self.output / path
        try:
            return path.resolve().relative_to(self.output).as_posix()
        except ValueError as exc:
            raise RuntimeError("Artifact path leaves the child campaign.") from exc

    def file(self, path, *, required=True, expected_sha256=None):
        name = self.relative(path)
        entry = self.store.state.get("files", {}).get(name)
        if entry is None:
            if required:
                raise RuntimeError("No verified child artifact descriptor: " + name)
            return None
        target = self.output / name
        if not target.is_file() or target.stat().st_size != entry.get("size") or digest(target) != entry.get("sha256"):
            raise RuntimeError("Child artifact missing or changed: " + name)
        if expected_sha256 is not None and entry["sha256"] != expected_sha256:
            raise RuntimeError("Child artifact differs from its evidence binding: " + name)
        return target

    def json(self, path, default=None, *, required=True, expected_sha256=None):
        target = self.file(path, required=required, expected_sha256=expected_sha256)
        return copy.deepcopy(default) if target is None else json.loads(target.read_text(encoding="utf-8"))


def _save(store, paths, updates, label):
    receipt = store.save(list(dict.fromkeys(Path(p) for p in paths)), updates, label)
    if not isinstance(receipt, Mapping) or not receipt.get("commit_sha"):
        raise RuntimeError("Child curation save did not return an immutable commit receipt.")
    # The store contract requires hash/readback verification before returning.
    if receipt.get("verified") is False or receipt.get("remote_verified") is False:
        raise RuntimeError("Child curation save was not remotely verified.")
    return dict(receipt)


class EvidenceImporter:
    """Copy verified original bytes; rebind only separately derived metadata."""
    def __init__(self, reader, output, binding):
        self.reader, self.output, self.binding = reader, Path(output).resolve(), copy.deepcopy(binding)
        self.files = {}
        self.pending = []

    def file(self, original, *, expected_sha256=None):
        source = Path(self.reader.file(original, expected_sha256=expected_sha256))
        name = self.reader.relative(original) if hasattr(self.reader, "relative") else source.relative_to(self.reader.output).as_posix()
        target = self.output / "lineage" / "v5_evidence" / name
        expected = expected_sha256 or digest(source)
        if not target.is_file() or target.stat().st_size != source.stat().st_size or digest(target) != expected:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".copy")
            shutil.copyfile(source, temporary)
            if digest(temporary) != expected:
                raise RuntimeError("Verified legacy evidence changed during its child-campaign copy.")
            temporary.replace(target)
        relative = target.relative_to(self.output).as_posix()
        self.files[relative] = {"source_path": name, "source_commit": self.binding["commit_sha"],
            "sha256": expected, "size": target.stat().st_size}
        self.pending.append(target)
        return str(target)

    def render(self, value):
        if not isinstance(value, Mapping):
            raise RuntimeError("A legacy reference record lacks its render object.")
        result = copy.deepcopy(dict(value))
        if result.get("html_path"):
            result["html_path"] = self.file(result["html_path"])
        frames = result.get("frame_paths", [])
        if not isinstance(frames, list):
            raise RuntimeError("Render frame list is invalid.")
        result["frame_paths"] = [self.file(path) for path in frames]
        result["attempts"] = [self.render(item) for item in result.get("attempts", [])]
        if result.get("success") is True and (not result.get("html_path") or not result["frame_paths"]):
            raise RuntimeError("Successful reference execution lacks HTML or captures.")
        return result

    def score(self, original, destination, *, task_id=None, evidence_kind=None):
        value = self.reader.json(original)
        if not isinstance(value, Mapping) or value.get("judge_fingerprint") != self.binding["judge_fingerprint"]:
            raise RuntimeError("Legacy judgment is not bound to the verified source judge.")
        if task_id is not None and value.get("task_id", task_id) != task_id:
            raise RuntimeError("Legacy judgment belongs to another task.")
        if evidence_kind is not None and value.get("valid") is True and value.get("evidence_kind") != evidence_kind:
            raise RuntimeError("Historical preview evidence cannot become executed evidence.")
        result = copy.deepcopy(dict(value))
        original_path = self.file(original)
        attempts, images = result.get("attempts", []), result.get("images", [])
        if not isinstance(attempts, list) or not isinstance(images, list):
            raise RuntimeError("Legacy judgment lacks typed raw-evidence lists.")
        if result.get("valid") is True and (not attempts or not images):
            raise RuntimeError("A valid legacy score lacks raw generations or images.")
        for attempt in attempts:
            if not isinstance(attempt, Mapping) or not attempt.get("raw_path"):
                raise RuntimeError("Legacy raw generation evidence is absent.")
            attempt["raw_path"] = self.file(attempt["raw_path"])
        if result.get("valid") is True:
            from v5_judge import validate_assessment
            raw_agrees = False
            expected_axes, expected_confidence, expected_defects, expected_payload = _payload(result)
            for attempt in attempts:
                try:
                    parsed = validate_assessment(Path(attempt["raw_path"]).read_text(encoding="utf-8"))
                except (ValueError, UnicodeError):
                    continue
                actual_axes, actual_confidence, actual_defects, actual_payload = _payload(parsed)
                if (actual_axes == expected_axes and actual_confidence == expected_confidence
                        and actual_defects == expected_defects
                        and all(actual_payload[key] == expected_payload[key]
                            for key in ("visible_evidence", "temporal_observation"))):
                    raw_agrees = True
            if not raw_agrees:
                raise RuntimeError("Legacy parsed axes disagree with all committed raw judge responses.")
        for image in images:
            if not isinstance(image, Mapping) or not image.get("path") or not image.get("source_sha256"):
                raise RuntimeError("Legacy score has an image without its source hash.")
            image["path"] = self.file(image["path"], expected_sha256=image["source_sha256"])
        if result.get("execution_evidence") is not None:
            result["execution_evidence"] = self.render(result["execution_evidence"])
        result["v6_evidence_import"] = {**copy.deepcopy(self.binding),
            "original_judge_path": original_path, "original_judge_sha256": digest(Path(original_path)),
            "transformation": "artifact paths rebound; original judge values and raw bytes retained",
            "legacy_quality_100_is_unweighted": True}
        write_json(destination, result)
        self.pending.append(Path(destination))
        return result

    def task(self, original):
        task = copy.deepcopy(original)
        for key, hash_key in (("preview_path", "preview_sha256"), ("source_preview_path", "source_preview_sha256")):
            if task.get(key):
                task[key] = self.file(task[key], expected_sha256=task.get(hash_key))
        if task.get("source_row_path"):
            task["source_row_path"] = self.file(task["source_row_path"])
        for key in ("preview_provenance", "source_preview_provenance"):
            if isinstance(task.get(key), Mapping) and task[key].get("path"):
                task[key]["path"] = self.file(task[key]["path"], expected_sha256=task[key].get("sha256"))
        return task


def validate_source_tasks(tasks, *, expected_source_rows=4146):
    """Preserve official and legacy heldouts, including transitive duplicates."""
    if not isinstance(tasks, list) or len(tasks) != expected_source_rows:
        raise RuntimeError("Source task denominator differs from its pinned source inventory.")
    if len({source_key(task) for task in tasks}) != len(tasks):
        raise RuntimeError("Source rows do not have unique official split/source IDs.")
    parent = list(range(len(tasks)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, task in enumerate(tasks):
        for key in ("source_id", "prompt_sha256", "reference_sha256"):
            value = task.get(key)
            if not value:
                continue
            identity = (key, value)
            if identity in seen:
                a, b = find(i), find(seen[identity])
                parent[max(a, b)] = min(a, b)
            else:
                seen[identity] = i
    components = {}
    for i, task in enumerate(tasks):
        components.setdefault(find(i), []).append(task)
    eligible = {}
    for members in components.values():
        candidates = [task for task in members if task.get("is_training_eligible") is True]
        if not candidates:
            continue
        if len(candidates) != 1 or any(task.get("source_split") != "train" for task in members):
            raise RuntimeError("Training crosses an official-split duplicate component.")
        if any(task.get("task_id") in PREVIOUS_HOLDOUT_IDS for task in members):
            raise RuntimeError("A previously evaluated component entered training.")
        task = candidates[0]
        if task.get("partition") != "train" or task.get("duplicate_representative") is not True:
            raise RuntimeError("An eligible training row is not the fixed duplicate representative.")
        for field, hash_field in (("reference_html", "reference_sha256"), ("target_response", "target_response_sha256")):
            if not isinstance(task.get(field), str) or digest(task[field]) != task.get(hash_field):
                raise RuntimeError("Source training target differs from its preserved hash: " + field)
        ident = task["task_id"]
        if ident in eligible:
            raise RuntimeError("Duplicate eligible task identity.")
        eligible[ident] = task
    from v5_data import assert_disjoint
    assert_disjoint({name: [task for task in tasks if task.get("partition") == name] for name in ("train", "dev", "test")})
    return eligible


def _verify_render_html(render, target):
    if render.get("html_path"):
        path = Path(render["html_path"])
        if not path.is_file() or digest(path) != target["reference_sha256"]:
            raise RuntimeError("Execution HTML is not the exact candidate target.")


def _verify_score_render(score, render):
    if score.get("valid") is not True:
        return
    if score.get("evidence_kind") != "executed" or score.get("runtime_execution_verified") is not True:
        raise RuntimeError("A training judgment lacks executed-image provenance.")
    frames = {str(Path(p).resolve()) for p in render.get("frame_paths", [])}
    image_paths = {str(Path(item["path"]).resolve()) for item in score.get("images", [])}
    if not image_paths or not image_paths <= frames:
        raise RuntimeError("Judge images are not captures of this reference execution.")
    for image in score["images"]:
        if digest(Path(image["path"])) != image.get("source_sha256"):
            raise RuntimeError("Judge input image changed after its recorded observation.")
    if not score.get("attempts"):
        raise RuntimeError("A valid executed score lacks raw generation evidence.")
    if score.get('grading_revision'):
        from v6_grading import verify_score
        verify_score(score)
    elif not score.get("v6_evidence_import"):
        from v5_judge import validate_assessment
        expected_axes, expected_confidence, expected_defects, expected_payload = _payload(score)
        agrees = False
        for attempt in score["attempts"]:
            path = Path(attempt["raw_path"])
            try:
                parsed = validate_assessment(path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeError):
                continue
            actual_axes, actual_confidence, actual_defects, actual_payload = _payload(parsed)
            agrees = agrees or (actual_axes == expected_axes and actual_confidence == expected_confidence
                and actual_defects == expected_defects and all(actual_payload[key] == expected_payload[key]
                    for key in ("visible_evidence", "temporal_observation")))
        if not agrees:
            raise RuntimeError("Executed score disagrees with its raw generation evidence.")
    execution = score.get("execution_evidence") or {}
    if str(Path(execution.get("html_path", "")).resolve()) != str(Path(render.get("html_path", "")).resolve()):
        raise RuntimeError("Judge and reference render HTML bindings differ.")


def _measured_selection(report, maximum_batch_size, max_new_tokens):
    """Select only complete full-stress plus valid ordinary measurements."""
    probes = {item.get("probe_path"): item for item in report.get("probes", [])}
    eligible = []
    def safe(probe):
        return bool(probe and probe.get("status") == "completed"
            and probe.get("eligible_for_capacity_selection") is True
            and probe.get("gpu_execution_performed") is True
            and probe.get("headroom", {}).get("passes") is True)
    for candidate in report.get("candidates", []):
        size = candidate.get("batch_size")
        if (isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= maximum_batch_size
                or candidate.get("eligible_for_selection") is not True
                or candidate.get("memory_safe_at_full_output_budget") is not True):
            continue
        full = probes.get(candidate.get("full_probe_path"))
        ordinary = [probes.get(path) for path in candidate.get("ordinary_probe_paths", [])]
        fraction = report.get("policy", {}).get("minimum_throughput_valid_fraction", .8)
        repetitions = report.get("policy", {}).get("ordinary_probe_repetitions", 2)
        rate = candidate.get("valid_rows_per_gpu_generation_second")
        if (not safe(full) or full.get("phase") != "full_stress" or full.get("full_output_budget_exercised") is not True
                or full.get("requested_output_tokens_per_row") != max_new_tokens
                or full.get("actual_batch_size") != size or len(ordinary) != repetitions
                or not all(safe(item) and item.get("phase") == "ordinary" and item.get("actual_batch_size") == size
                    and (item.get("valid_json_fraction") or 0) >= fraction for item in ordinary)
                or isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0):
            continue
        eligible.append((candidate, full))
    if not eligible:
        return None
    candidate, full = min(eligible, key=lambda pair: (-pair[0]["valid_rows_per_gpu_generation_second"],
        pair[0]["full_peak_reserved_bytes"], pair[0]["batch_size"]))
    size, width = candidate["batch_size"], full["input_width"]
    limits = {"maximum_batch_size": size, "maximum_padded_input_tokens": size * width,
        "maximum_padded_input_and_completion_tokens": size * (width + max_new_tokens),
        "maximum_profile_prompt_tokens": width,
        "maximum_profile_pixel_patches": max(row["pixel_patches"] for row in report["representative_profiles"]),
        "maximum_total_input_pixel_patches": full["total_input_pixel_patches"],
        "required_headroom_bytes": candidate["required_headroom_bytes"]}
    return {"selected_batch_size": size, "selected_candidate": copy.deepcopy(candidate),
        "selected_runtime_limits": limits, "selected_full_probe_sha256": full["probe_sha256"]}


def ensure_measured_capacity(backend, requests, output_dir, *, deadline_unix=None, save_evidence=None):
    """A diagnostic timebox cannot require a manual rerun of a live runtime.

    Legacy time_budget means zero complete eligible candidates. A single bounded
    continuation proves a size-one baseline with a full-output probe allowance
    up to 900 seconds, then all original ordinary-probe requirements. It does not
    retry fatal CUDA errors, waive headroom, reuse another runtime, or manufacture
    a safe configuration from a warmup. Real explicit session deadlines remain
    hard boundaries. Probe outputs never become dataset quality observations.
    """
    from v5_reference_autotune import _Autotuner, profile_requests, capacity_failure_summary
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = backend.autotune(requests, root / "initial", deadline_unix=deadline_unix)
    if callable(save_evidence):
        save_evidence(root, "initial capacity diagnostic " + str(report.get("status")))
    if report.get("status") == "selected":
        return report
    if backend.policy["autotune"].get("batch_aware_capacity_search"):
        # The legacy continuation grades only the first representative at B=1.
        # It must not undo the matched-panel gate or exceed its search budget.
        raise RuntimeError("Matched-panel capacity search has no fully qualified configuration: "
            + str(report.get("status")) + "; " + capacity_failure_summary(report)
            + "; evidence: " + str(root / "initial" / "autotune_report.json")
            + ". No unmatched singleton fallback or automatic search repetition.")
    if report.get("status") != "time_budget":
        raise RuntimeError("Capacity measurement failed without a timebox-only recovery: " + str(report.get("status"))
            + "; " + capacity_failure_summary(report) + "; evidence: " + str(root / "initial" / "autotune_report.json"))
    selected = _measured_selection(report, backend.policy["maximum_batch_size"], backend.policy["max_new_tokens"])
    if selected is not None:
        final = {**copy.deepcopy(report), **selected, "status": "selected",
            "v6_continuation": "selected completed measured candidate after search timebox"}
    else:
        # Finishing this small mandatory baseline is distinct from restarting
        # the broad capacity search or retrying an unchanged failed generation.
        continuation = root / "bounded_singleton_completion"
        tuner = _Autotuner(backend, requests, continuation, deadline_unix)
        tuner.policy["full_probe_max_seconds"] = 900.0
        required = 900.0 + tuner.policy["ordinary_probe_repetitions"] * backend.policy["max_generation_seconds"] + 60.0
        tuner.deadline = time.time() + required
        if deadline_unix is not None:
            tuner.deadline = min(tuner.deadline, float(deadline_unix) - tuner.policy["checkpoint_reserve_seconds"])
        if tuner.deadline - time.time() < required - 1:
            raise RuntimeError("The explicit session deadline prevents a bounded full-output singleton measurement; progress is saved but incomplete.")
        tuner.report["policy"] = copy.deepcopy(tuner.policy)
        tuner.report["v6_continuation"] = {"reason": "initial_tuning_timebox_without_complete_candidate",
            "initial_report_path": str(root / "initial" / "autotune_report.json"),
            "baseline_only": True, "maximum_additional_seconds": required,
            "full_output_probe_max_seconds": 900.0, "manual_rerun_required": False}
        tuner.profiles, exclusions = profile_requests(backend, requests, continuation / "representatives")
        tuner.report.update(representative_profiles=tuner.profiles, representative_exclusions=exclusions,
            representative_selection_uses_quality_scores=False)
        if not tuner.profiles:
            tuner.report.update(status="inconclusive_no_safe_configuration", reason="no_eligible_executed_representatives")
            tuner._save()
            if callable(save_evidence):
                save_evidence(root, "bounded capacity diagnostic failed")
            raise RuntimeError("No valid executed representative was available for the capacity baseline.")
        try:
            tuner._full_and_normal(1)
            tuner._save()
        except BaseException:
            tuner._save()
            if callable(save_evidence):
                save_evidence(root, "bounded capacity diagnostic interrupted")
            raise
        selected = _measured_selection(tuner.report, backend.policy["maximum_batch_size"], backend.policy["max_new_tokens"])
        if selected is None:
            tuner.report.update(status="inconclusive_no_safe_configuration",
                reason="bounded_full_output_singleton_did_not_complete_memory_and_validity_requirements")
            tuner._save()
            if callable(save_evidence):
                save_evidence(root, "bounded capacity diagnostic failed")
            raise RuntimeError("The bounded singleton capacity check failed: " + capacity_failure_summary(tuner.report)
                + "; evidence: " + str(continuation / "autotune_report.json") + ". No automatic repeat is scheduled.")
        final = {**copy.deepcopy(tuner.report), **selected, "status": "selected"}
    final["selection_interpretation"] = "Fastest eligible measured candidate; no maximum-capacity or global-optimality claim. Search timebox does not stop calibrated production."
    path = write_json(root / "v6_selected_capacity.json", final)
    backend._apply_autotune_report(final, path)
    if callable(save_evidence):
        save_evidence(root, "measured capacity continuation verified")
    return final


def _fresh_backend(cfg, output, store, judge, engine, representatives):
    from v5_campaign import calibrate, render_checked, CALIBRATION_HTML, _record_paths
    from v5_reference_batch import ReferenceBatchJudge
    from PIL import Image
    label = "v6_reference_" + str(cfg.get("session_id", "runtime"))
    calibrate(cfg, output, store, judge, engine, label)
    backend = ReferenceBatchJudge(judge, serial_score=judge.score)
    root = output / "calibration" / label / "capacity"
    ensure_measured_capacity(backend, representatives, root,
        deadline_unix=cfg.get("v6_session_deadline_unix"),
        save_evidence=lambda folder, label: _save(store, [folder], {}, label))
    controls = output / "calibration" / label / "production_controls"
    controls.mkdir(parents=True, exist_ok=True)
    good = render_checked(engine, CALIBRATION_HTML, label + "_red_cube")
    if good.get("success") is not True:
        raise RuntimeError("Known-good production calibration scene did not execute.")
    blank = controls / "blank.png"
    Image.new("RGB", (640, 480), (219, 234, 254)).save(blank)
    task = {"task_id": "known_red_cube", "prompt_text": "Show one clearly visible solid red cube resting on a flat light gray floor. Use a three-quarter camera view and clear lighting.", "expected_objects": ["red cube", "floor"], "level": 1}
    backend.warmup(task, good["frame_paths"], [str(blank)], controls / "warmup", good_render=good)
    result = backend.calibrate(task, good["frame_paths"], [str(blank)], controls, good_render=good)
    _save(store, [controls, *_record_paths(good)], {"judge": {"v6_reference_calibration": {
        "passed": result.get("passed") is True, "path": str(controls.relative_to(output) / "batch_calibration.json"),
        "reference_execution_fingerprint": backend.execution_fingerprint}}}, "V6 production visual controls")
    if result.get("passed") is not True:
        raise RuntimeError("Production judge failed known-scene/blank controls.")
    return backend


def run_curation(cfg, output, store, *, legacy_reader, legacy_binding, reader=None,
                 judge_factory=None, engine_factory=None, backend_factory=None):
    """Import, rescore, finish all eligible references, persist verified V6 data.

    Required legacy_binding: repo_id, immutable commit_sha, state_sha256,
    campaign_hash, judge_fingerprint. Optional factories support dependency-free
    behavioral checks; production uses the exact legacy renderer/raw judge and
    a V6 automatic capacity-continuation coordinator.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = {**dict(cfg), "output_dir": str(output)}
    binding = copy.deepcopy(dict(legacy_binding))
    for key in ("repo_id", "commit_sha", "state_sha256", "campaign_hash", "judge_fingerprint"):
        if not isinstance(binding.get(key), str) or not binding[key]:
            raise ValueError("Verified legacy provenance lacks " + key + ".")
    if not re.fullmatch(r"[0-9a-f]{40}", binding["commit_sha"]) or not re.fullmatch(r"[0-9a-f]{64}", binding["state_sha256"]):
        raise ValueError("Curation ancestry must be an immutable Hub commit and state SHA-256.")
    if Path(legacy_reader.output).resolve() == output:
        raise ValueError("V6 strict curation requires a separate child output/store.")
    if store.state.get("campaign_hash") == binding["campaign_hash"]:
        raise ValueError("Strict V6 curation cannot mutate the legacy campaign identity.")
    reader = reader or CheckedArtifacts(store, output)
    policy = QualityPolicy()
    tasks = legacy_reader.json("data/tasks.json")
    eligible = validate_source_tasks(tasks, expected_source_rows=int(cfg.get("expected_source_rows", 4146)))
    weights = {source_key(task): estimate_importance(task) for task in tasks}
    from v6_execution_compat import registered_curation_source_sha256
    identity = {"schema": SCHEMA, "legacy_source": binding, "tasks_sha256": digest(tasks),
        "curation_source_sha256": registered_curation_source_sha256(Path(__file__)),
        "quality_policy": policy.to_dict(), "importance_sha256": digest(weights),
        "candidate_selection": "all_eligible_official_train_representatives_no_accepted_count_cap",
        "minimum_train_examples": int(cfg.get("minimum_train_examples", 512)),
        "new_teacher_repair_attempts": 0, "legacy_teacher_evidence_preserved": True,
        "legacy_scores_observed_before_this_policy_existed": True,
        "importance_inputs_exclude_all_outputs_and_prior_scores": True}
    identity["curation_identity_sha256"] = digest(identity)
    from v6_grading import enabled, POLICY
    if enabled(cfg):
        identity['grading_policy'] = dict(POLICY)
        identity['historical_decisions_reused_without_recalculation'] = False
        identity['historical_axis_observations_reaggregated_for_strict_admission'] = True
        identity['fresh_source_covered_grading_scope'] = 'historical evidence missing or strict outcome unknown'
        identity.pop('curation_identity_sha256', None)
        identity['curation_identity_sha256'] = digest(identity)
    prior = reader.json("curation/quality_policy.json", None, required=False)
    if prior is not None and prior != identity:
        changed = sorted(key for key in set(prior) | set(identity) if prior.get(key) != identity.get(key))
        raise RuntimeError("V6 curation policy/source identity changed in fields: " + ", ".join(changed)
            + ". Existing evidence is preserved; unregistered scientific changes cannot resume this campaign.")
    if prior is not None:
        print("[resume] Registered curation identity matched; original policy verified. Explicit versioned grader amendment follows; completed decisions retain their original validator.", flush=True)
    imported = EvidenceImporter(legacy_reader, output, binding)
    if prior is None:
        paths = [write_json(output / "curation/quality_policy.json", identity),
            write_json(output / "curation/importance_weights.json", weights),
            write_json(output / "data/tasks.json", tasks)]
        for name in ("dev_loss_rows", "benchmark_tasks", "source_manifest", "fixed_panels", "duplicate_components", "quarantine", "prepare_report"):
            value = legacy_reader.json("data/" + name + ".json", None, required=False)
            if value is not None:
                paths.append(write_json(output / "data" / (name + ".json"), value))
        registration = _save(store, paths, {"curation": {"identity_sha256": identity["curation_identity_sha256"],
            "policy_registered": True, "status": "running"}}, "register strict >90 task-importance policy before replay")
    else:
        if reader.json("curation/importance_weights.json") != weights:
            raise RuntimeError("Saved task importance differs from the registered deterministic estimator.")
        registration = {"commit_sha": store.state.get("curation", {}).get("policy_registration_commit")}
    registration_path = output / "curation/policy_registration.json"
    registration_record = reader.json(registration_path, None, required=False)
    if registration_record is None:
        if not registration.get("commit_sha"):
            # A crash between registration and this tiny receipt is safe: the
            # committed policy exists, and no scores are processed until this
            # subsequent verified save establishes a current registration.
            registration = _save(store, [output / "curation/quality_policy.json", output / "curation/importance_weights.json"], {}, "verify policy registration before replay")
        registration_record = {"curation_identity_sha256": identity["curation_identity_sha256"],
            "commit_sha": registration["commit_sha"], "before_v6_admission_and_score_replay": True,
            "before_historical_v5_judgments": False}
        write_json(registration_path, registration_record)
        _save(store, [registration_path], {"curation": {"policy_registration_commit": registration["commit_sha"]}}, "bind V6 quality policy registration receipt")

    previews = reader.json("curation/preview_index.json", {}, required=False)
    manifest = reader.json("curation/reference_index.json", {}, required=False)
    accepted = reader.json("curation/accepted_train.json", [], required=False)
    if set(manifest) - set(eligible):
        raise RuntimeError("V6 reference index contains ineligible or held-out source identities.")
    accepted_by_id = {row.get("quality_admission", {}).get("original_id"): row for row in accepted}
    if len(accepted_by_id) != len(accepted) or None in accepted_by_id:
        raise RuntimeError("V6 accepted corpus lacks unique source-admission identities.")
    # Resume trusts only state-bound bytes and repeats the strict gate.
    for ident, entry in manifest.items():
        record = reader.json(entry["record_path"])
        if record.get("task_id") != ident or record.get("decision") != entry.get("decision"):
            raise RuntimeError("V6 index and detailed reference record disagree.")
        if entry["decision"].get("accepted"):
            target = accepted_by_id.get(ident)
            if target is None or target.get("task_id") != record.get("accepted_target_id"):
                raise RuntimeError("V6 accepted target and reference record disagree.")
            target_score = reader.json(record["admitted_judge_path"])
            target_render = record["admitted_render"]
            for item in [target_render, *target_render.get("attempts", [])]:
                if item.get("html_path"):
                    reader.file(item["html_path"])
                for path in item.get("frame_paths", []):
                    reader.file(path)
            for attempt in target_score.get("attempts", []):
                reader.file(attempt["raw_path"])
            for image in target_score.get("images", []):
                reader.file(image["path"], expected_sha256=image["source_sha256"])
            _verify_render_html(target_render, target)
            _verify_score_render(target_score, target_render)
            repeated = assess_quality(target_score, weights[source_key(eligible[ident])], policy, render=target_render)
            if repeated != entry["decision"] or not repeated["accepted"]:
                raise RuntimeError("Saved V6 target fails the exact registered strict admission rule.")
    if set(accepted_by_id) != {ident for ident, entry in manifest.items() if entry["decision"].get("accepted")}:
        raise RuntimeError("Accepted corpus contains unbound or missing admissions.")
    legacy_preview = legacy_reader.json("curation/preview_index.json", {}, required=False)
    legacy_refs = legacy_reader.json("curation/reference_index.json", {}, required=False)
    legacy_accepted = legacy_reader.json("curation/accepted_train.json", [], required=False)
    legacy_by_id = {row.get("repair_lineage", {}).get("original_task_id", row.get("task_id")): row for row in legacy_accepted}
    historical_count = len(legacy_accepted)
    pending_files = []
    pending_renders = reader.json("curation/pending_renders.json", {}, required=False)
    if not isinstance(pending_renders, dict) or set(pending_renders) - set(eligible):
        raise RuntimeError("Pending V6 renders contain an ineligible source identity.")
    from v6_grading import prepare_unknown_replay
    grading_amendment = prepare_unknown_replay(output, store, reader, manifest, pending_renders, eligible, identity['curation_identity_sha256'])
    for ident in list(pending_renders):
        if ident in manifest:
            pending_renders.pop(ident)
    # Operational health is not the dataset's acceptance/unknown rate. Restore
    # typed evidence from the exact committed snapshot; do not regrade any row.
    from v6_judge_health import JudgeHealthAudit
    from v6_grading import IMPLEMENTATION_REVISION as ACTIVE_GRADER
    judge_health = JudgeHealthAudit(cfg.get("maximum_unknown_fraction", .2), active_implementation=ACTIVE_GRADER)
    from v6_parallel_execution import RecoveryCanary, REVISION as PARALLEL_REVISION
    current_execution_health = JudgeHealthAudit(cfg.get("maximum_unknown_fraction", .2), active_implementation=ACTIVE_GRADER)
    for _ident, _entry in manifest.items():
        if _entry.get("origin") != "fresh_v6_executed_reference":
            continue
        _record = reader.json(_entry["record_path"])
        _score_path = _record.get("admitted_judge_path") or _record.get("judge_path")
        if not _score_path:
            raise RuntimeError("A saved fresh reference lacks its judge evidence: " + _ident)
        _score = reader.json(_score_path)
        _render = _record.get("admitted_render") or _record.get("render")
        judge_health.observe(_ident, _entry["decision"], _score, _render, reader=reader)
        if _record.get('parallel_execution_revision') == PARALLEL_REVISION:
            current_execution_health.observe(_ident, _entry["decision"], _score, _render, reader=reader)
    print(judge_health.console(), flush=True)
    canary_path = 'curation/recovery_canaries/' + PARALLEL_REVISION + '/canary.json'
    recovery_canary = RecoveryCanary(judge_health, current_execution_health,
        reader.json(canary_path, None, required=False))
    commit_every = int(cfg.get("reference_commit_every", 8))
    if not 1 <= commit_every <= 512:
        raise ValueError("reference_commit_every must be from 1 to 512.")
    imported_files = reader.json("curation/imported_evidence.json", {}, required=False)
    from v6_grading import enabled
    upgraded_grading = enabled(cfg)
    repair_candidates = {}
    historical_replay = Counter({
        'eligible_total': len(eligible),
        'historical_index_records': len(legacy_refs),
        'already_current_policy_outcomes': len(manifest),
        'historical_found': 0,
        'historical_loaded': 0,
        'historical_valid': 0,
        'historical_source_matched': 0,
        'historical_strict_pass': 0,
        'historical_strict_reject': 0,
        'historical_unknown': 0,
        'historical_reaggregated_as_current_outcome': 0,
        'fresh_required_missing_history': 0,
        'fresh_required_unknown_history': 0,
    })
    historical_record_bindings = reader.json('curation/historical_replay_bindings.json', {}, required=False)
    if not isinstance(historical_record_bindings, dict) or set(historical_record_bindings) - set(eligible):
        raise RuntimeError('Historical replay bindings contain an ineligible source identity.')
    from v6_grading_parent import ParentRenders
    parent_renders = ParentRenders(cfg, output, store) if upgraded_grading else None

    def save(status):
        imported_files.update(imported.files)
        counts = Counter(entry["decision"]["status"] for entry in manifest.values())
        report = {"schema": SCHEMA, "status": status, "curation_identity_sha256": identity["curation_identity_sha256"],
            "policy_registration_commit": registration_record["commit_sha"], "source": binding,
            "source_rows": len(tasks), "eligible_training_representatives": len(eligible),
            "preview_audited_rows": len(previews), "reference_outcomes": len(manifest),
            "all_eligible_references_accounted_for": len(manifest) == len(eligible),
            "accepted": len(accepted), "minimum_required": identity["minimum_train_examples"],
            "observed_outcomes": dict(counts), "pending_reference_count": len(eligible) - len(manifest),
            "historical_v5_accepted_under_70_policy": historical_count,
            "historical_count_is_not_strict_quality_count": True,
            "historical_replay": dict(sorted(historical_replay.items())),
            "legacy_reference_index_sha256": digest(legacy_refs),
            "historical_replay_bindings_sha256": digest(historical_record_bindings),
            "historical_decisions_reused_without_recalculation": False,
            "historical_axis_observations_reaggregated_for_strict_admission": True,
            "fresh_source_covered_grading_scope": "historical evidence missing or strict outcome unknown",
            "quality_policy": policy.to_dict(),
            "preview_rejections_exclude_reference_execution": False, "accepted_count_cap": None,
            "new_teacher_repair_attempts": 0, "imported_teacher_targets_accepted": sum(bool(row.get("repair_lineage")) for row in accepted),
            "quality_unknowns_remain_unknown": True,
            "judge_health_summary": {k:v for k,v in judge_health.snapshot().items() if k != "rows"},
            "parallel_execution_health": {k:v for k,v in current_execution_health.snapshot().items() if k != "rows"},
            "parallel_recovery_canary": copy.deepcopy(recovery_canary.state),
            "active_grading_amendment": grading_amendment,
            "verified_pending_renders": len(pending_renders),
            "excluded_source_rows": dict(Counter(task.get("quarantine_reason", task.get("partition", "unknown"))
                for task in tasks if task.get("task_id") not in eligible)),
            "coverage": {key: dict(Counter(str(row.get(key, "unknown")) for row in accepted))
                for key in ("domain", "complexity_band", "voxel", "length_band")}}
        paths = [write_json(output / "curation/preview_index.json", previews),
            write_json(output / "curation/reference_index.json", manifest),
            write_json(output / "curation/accepted_train.json", accepted),
            write_json(output / "curation/imported_evidence.json", imported_files),
            write_json(output / "curation/historical_replay_bindings.json", historical_record_bindings),
            write_json(output / "curation/pending_renders.json", pending_renders),
            write_json(output / "curation/judge_health.json", judge_health.snapshot()),
            write_json(output / "curation/curation_report.json", report), *pending_files, *imported.pending]
        # Carry the previous measured batch's telemetry in the next normal commit.
        if recovery_canary.state is not None:
            paths.append(write_json(output / canary_path, recovery_canary.state))
        _throughput = output / 'curation/parallel_throughput.jsonl'
        if _throughput.is_file(): paths.append(_throughput)
        updates = {"curation": {"status": status, "reference": report}}
        if status == "completed":
            updates["phase_statuses"] = {"curate": "completed"}
        _save(store, paths, updates, "strict V6 curation " + str(len(manifest)) + "/" + str(len(eligible)))
        pending_files.clear()
        imported.pending.clear()
        return report

    # All 4,146 publisher-preview rows stay visible in the audit denominator.
    # Their raw score is reused where available, but a bad/missing preview never
    # suppresses a training representative's fresh-reference assessment.
    for offset, task in enumerate(tasks):
        key = source_key(task)
        if key in previews:
            continue
        entry = legacy_preview.get(key)
        folder = output / "curation/previews" / digest(key)[:24]
        if entry and entry.get("judge_path"):
            score = imported.score(entry["judge_path"], folder / "judge.json", task_id=task["task_id"], evidence_kind="preview")
            decision = assess_quality(score, weights[key], policy, require_execution=False)
            path = str((folder / "judge.json").relative_to(output))
        else:
            decision = assess_quality({"valid": False}, weights[key], policy, require_execution=False)
            decision["reason"] = "source_preview_judgment_unavailable"
            path = None
        previews[key] = {"source_id": task["source_id"], "source_split": task["source_split"],
            "judge_path": path, "decision": decision, "used_to_exclude_reference_execution": False}
        if len(previews) % max(32, commit_every) == 0:
            save("running")
            print(f"[V6 preview audit] {len(previews)}/{len(tasks)}; strict weighted scores recomputed, raw evidence preserved", flush=True)
    save("running")

    def admit(ident, record, target, score, render, score_path, *, from_legacy=False):
        _verify_render_html(render, target)
        _verify_score_render(score, render)
        decision = assess_quality(score, weights[source_key(eligible[ident])], policy, render=render)
        chosen = target if decision["accepted"] else None
        record.update(task_id=ident, decision=decision, accepted_target_id=chosen["task_id"] if chosen else None,
            admitted_judge_path=score_path if chosen else None, admitted_render=render if chosen else None,
            curation_identity_sha256=identity["curation_identity_sha256"],
            importance_sha256=weights[source_key(eligible[ident])]["importance_sha256"])
        folder = output / "curation/references" / ident
        record_path = str((folder / "reference.json").relative_to(output))
        if chosen is not None:
            chosen = imported.task(chosen) if from_legacy else copy.deepcopy(chosen)
            chosen["legacy_quality_admission"] = copy.deepcopy(chosen.get("quality_admission"))
            chosen["quality_admission"] = {"decision": decision, "record_path": record_path, "original_id": ident,
                "judge_fingerprint": score["judge_fingerprint"], "quality_policy_sha256": digest(policy.to_dict()),
                "importance_sha256": record["importance_sha256"], "policy_registration_commit": registration_record["commit_sha"]}
            accepted.append(chosen)
        write_json(folder / "reference.json", record)
        pending_files.append(folder)
        manifest[ident] = {"record_path": record_path, "decision": decision, "accepted_target_id": record["accepted_target_id"],
            "origin": record["origin"]}
        pending_renders.pop(ident, None)
        return decision

    fresh = []
    for ident, task in eligible.items():
        if ident in manifest:
            continue
        entry = legacy_refs.get(ident)
        if entry is None:
            historical_replay['fresh_required_missing_history'] += 1
            fresh.append(ident)
            continue
        historical_replay['historical_found'] += 1
        raw = legacy_reader.json(entry["record_path"])
        if raw.get("task_id") != ident or raw.get("decision") != entry.get("decision"):
            raise RuntimeError("Legacy reference index and verified detailed record disagree.")
        historical_replay['historical_loaded'] += 1
        legacy_record_copy = imported.file(entry["record_path"])
        folder = output / "curation/references" / ident
        rendered = imported.render(raw["render"])
        score = imported.score(raw["judge_path"], folder / "legacy_judge.json", task_id=ident, evidence_kind="executed")
        _verify_render_html(rendered, task)
        _verify_score_render(score, rendered)
        historical_replay['historical_source_matched'] += 1
        score_path = str((folder / "legacy_judge.json").relative_to(output))
        decision = assess_quality(score, weights[source_key(task)], policy, render=rendered)
        target = task
        record = {"origin": "verified_v5_axis_evidence_reaggregated", "legacy_reference_path": entry["record_path"],
            "legacy_source": binding, "legacy_decision": copy.deepcopy(raw.get("decision")),
            "historical_decision_reused_without_recalculation": False,
            "historical_axis_observations_reaggregated_under_current_strict_policy": True,
            "render": rendered, "judge_path": score_path, "repair": None}
        repair = raw.get("repair")
        if isinstance(repair, Mapping) and repair.get("proposal_path"):
            proposal = legacy_reader.json(repair["proposal_path"])
            imported.file(repair["proposal_path"])
            for path_key in ("raw_path", "html_path"):
                if proposal.get(path_key):
                    imported.file(proposal[path_key])
            record["repair"] = {"legacy_proposal_path": repair["proposal_path"], "status": "preserved_not_admitted"}
            old_target = legacy_by_id.get(ident)
            if (not decision["accepted"] and old_target is not None and old_target.get("task_id") != ident
                    and repair.get("render") is not None and repair.get("judge_path")):
                repaired_render = imported.render(repair["render"])
                repaired_score = imported.score(repair["judge_path"], folder / "legacy_repair_judge.json", task_id=ident, evidence_kind="executed")
                if (old_target.get("source_split") != "train" or old_target.get("partition") != "train"
                        or old_target.get("component_id") != task.get("component_id")
                        or old_target.get("task_id") != raw.get("accepted_target_id")
                        or old_target.get("task_id") != entry.get("accepted_target_id")
                        or old_target.get("reference_html") != proposal.get("html_code")
                        or old_target.get("target_response") != "```html\n" + proposal.get("html_code", "") + "\n```"
                        or digest(old_target.get("target_response", "")) != old_target.get("target_response_sha256")
                        or old_target.get("reasoning_content")
                        or old_target.get("repair_lineage", {}).get("old_reasoning_reused_for_supervision") is not False):
                    raise RuntimeError("Legacy repaired target lacks exact train-only, non-inherited-reasoning lineage.")
                _verify_render_html(repaired_render, old_target)
                _verify_score_render(repaired_score, repaired_render)
                repair_decision = assess_quality(repaired_score, weights[source_key(task)], policy, render=repaired_render)
                record["repair"].update(render=repaired_render, judge_path=str((folder / "legacy_repair_judge.json").relative_to(output)), decision=repair_decision)
                if repair_decision["accepted"]:
                    target, score, rendered = old_target, repaired_score, repaired_render
                    score_path = record["repair"]["judge_path"]
                    decision = repair_decision
        if score.get('valid') is True:
            historical_replay['historical_valid'] += 1
        evidence_import = score.get('v6_evidence_import') or {}
        original_judge_sha256 = evidence_import.get('original_judge_sha256')
        if not isinstance(original_judge_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', original_judge_sha256):
            raise RuntimeError('Imported historical judgment lacks its exact original SHA-256.')
        historical_record_bindings[ident] = {
            'legacy_record_path': entry['record_path'],
            'legacy_record_sha256': digest(Path(legacy_record_copy)),
            'legacy_judge_path': evidence_import.get('original_judge_path'),
            'legacy_judge_sha256': original_judge_sha256,
            'source_reference_sha256': task['reference_sha256'],
            'selected_target_id': target['task_id'],
            'selected_target_html_sha256': digest(target['reference_html']),
            'legacy_decision_sha256': digest(raw.get('decision')),
            'strict_reaggregated_decision_sha256': digest(decision),
            'strict_status': decision['status'],
            'strict_accepted': bool(decision['accepted']),
            'source_commit': binding['commit_sha'],
            'source_state_sha256': binding['state_sha256'],
        }
        if decision['status'] == 'unknown':
            historical_replay['historical_unknown'] += 1
            historical_replay['fresh_required_unknown_history'] += 1
            if upgraded_grading:
                original_render = imported.render(raw['render'])
                pending_renders[ident] = {'reference_sha256': task['reference_sha256'],
                    'curation_identity_sha256': identity['curation_identity_sha256'], 'render': original_render}
                if target.get('task_id') != ident:
                    repair_candidates[ident] = {'target': target, 'render': rendered, 'record': record}
            # One fresh source-covered observation may resolve incomplete historical
            # evidence; the old unknown evidence remains preserved, never zeroed.
            record["status"] = "pending_fresh_v6_observation"
            write_json(folder / "legacy_reference_evidence.json", record)
            pending_files.append(folder)
            fresh.append(ident)
        else:
            if decision['accepted']:
                historical_replay['historical_strict_pass'] += 1
            else:
                historical_replay['historical_strict_reject'] += 1
            admit(ident, record, target, score, rendered, score_path, from_legacy=True)
            historical_replay['historical_reaggregated_as_current_outcome'] += 1
        if (len(manifest) + len(fresh)) % commit_every == 0:
            save("running")
            progress = dict(sorted(historical_replay.items()))
            progress.update(current_policy_outcomes=len(manifest), pending_fresh_observations=len(fresh))
            print('[V6 historical replay] ' + json.dumps(progress, sort_keys=True), flush=True)
    save("running")
    progress = dict(sorted(historical_replay.items()))
    progress.update(current_policy_outcomes=len(manifest), pending_fresh_observations=len(fresh))
    print('[V6 historical replay complete] ' + json.dumps(progress, sort_keys=True), flush=True)

    if recovery_canary.check():
        save("blocked_judge_technical_failure_rate")
        raise RuntimeError(judge_health.failure_message())
    judge = engine = None
    if fresh:
        from v5_campaign import renderer, render_checked, _small_task, _record_paths
        from v5_judge import ExternalVisualJudge
        if engine_factory is None:
            from v5_runtime_assets import THREE_SHA256
            asset_name = "assets/three_0.160.0.module.js"
            dependency = reader.file(asset_name, required=False, expected_sha256=THREE_SHA256)
            if dependency is None:
                imported_dependency = Path(imported.file(asset_name, expected_sha256=THREE_SHA256))
                dependency = output / asset_name
                dependency.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(imported_dependency, dependency)
                pending_files.append(dependency)
                save("running")
        judge = (judge_factory or ExternalVisualJudge)(cfg, output / "curation/judge_runtime")
        engine = (engine_factory or renderer)(cfg, output / "curation/renders")
        render_ahead = None
        try:
            judge.initialize()
            if not upgraded_grading and judge.fingerprint != binding["judge_fingerprint"]:
                raise RuntimeError("V6 raw axis observations require the registered original judge identity.")
            from v6_parallel_execution import RenderAhead, log_batch
            render_ahead = RenderAhead(cfg, output / 'curation/render_ahead', engine.fingerprint,
                factory=engine_factory, render_function=render_checked)
            queued_sources = {}
            def queue_reference(ident):
                # Parent/cache access and evidence registration stay on the
                # coordinator. Worker threads receive only HTML and an ID.
                if ident in pending_renders or ident in queued_sources:
                    return
                task = eligible[ident]
                rendered = parent_renders.get(ident, task) if parent_renders is not None else None
                if rendered is not None and rendered.get('renderer_fingerprint') != engine.fingerprint:
                    rendered = None
                if rendered is not None and parent_renders.pending:
                    pending_files.extend(parent_renders.pending); parent_renders.pending.clear()
                queued_sources[ident] = rendered
                if rendered is None:
                    render_ahead.submit(ident, task['reference_html'])

            def reference_render(ident):
                task = eligible[ident]
                cached = pending_renders.get(ident)
                if cached is not None:
                    if (cached.get("reference_sha256") != task["reference_sha256"]
                            or cached.get("curation_identity_sha256") != identity["curation_identity_sha256"]):
                        raise RuntimeError("A saved pending render belongs to another source target or curation policy.")
                    rendered = cached["render"]
                    for item in [rendered, *rendered.get("attempts", [])]:
                        if item.get("html_path"):
                            reader.file(item["html_path"])
                        for path in item.get("frame_paths", []):
                            reader.file(path)
                    _verify_render_html(rendered, task)
                    return rendered
                queue_reference(ident)
                rendered = queued_sources.pop(ident)
                if rendered is None:
                    rendered = render_ahead.result(ident)
                _verify_render_html(rendered, task)
                pending_renders[ident] = {"reference_sha256": task["reference_sha256"],
                    "curation_identity_sha256": identity["curation_identity_sha256"], "render": rendered}
                pending_files.extend(_record_paths(rendered))
                return rendered

            representatives = []
            # Representatives depend only on source order and successful
            # execution, never scores. Their real production judgments follow.
            lookahead = min(len(fresh), int(cfg.get("reference_autotune", {}).get("representative_lookahead", 32)))
            unique_limit = int(cfg.get("reference_autotune", {}).get("representative_unique_limit", 8))
            for upcoming in fresh[:min(lookahead, render_ahead.workers * 2)]:
                queue_reference(upcoming)
            for ident in fresh[:lookahead]:
                task = eligible[ident]
                rendered = reference_render(ident)
                if rendered.get("success") is True:
                    representatives.append({"task": _small_task(task), "render": rendered, "frame_paths": rendered["frame_paths"],
                        "output_dir": output / "curation/references" / ident / "capacity_input"})
                    if len(representatives) >= unique_limit:
                        break
            save("running")
            if not representatives:
                raise RuntimeError("No successful reference among the bounded representative lookahead; inspect renderer evidence before further grading.")
            backend = (backend_factory or _fresh_backend)(cfg, output, store, judge, engine, representatives)
            offset = 0
            while offset < len(fresh):
                # Use the measured live size, with bounded render-ahead. The
                # batch adapter itself splits longer inputs and CUDA OOM groups.
                size = recovery_canary.batch_limit(max(1, int(backend.effective_batch_size)))
                ids = fresh[offset:offset + size]
                batch_started = time.perf_counter()
                # Render the next bounded window while the current GPU batch
                # decodes and its single-writer checkpoint is being saved.
                for upcoming in fresh[offset:offset + size + min(size, render_ahead.workers * 2)]:
                    queue_reference(upcoming)
                requests, renders = [], {}
                for ident in ids:
                    task = eligible[ident]
                    rendered = reference_render(ident)
                    renders[ident] = rendered
                    requests.append({"task": _small_task(task), "frame_paths": rendered.get("frame_paths", []), "render": rendered,
                        "output_dir": output / "curation/references" / ident / "judge"})
                # Renders are local until this batch's atomic outcome checkpoint.
                # One remote transaction per returned batch, not a pre-render
                # transaction plus a second outcome transaction per singleton.
                # Exception handling below flushes pending renders/evidence.
                scores = backend.score_many(requests)
                if len(scores) != len(ids):
                    raise RuntimeError("Fresh judge response count differs from source request count.")
                for ident, score in zip(ids, scores):
                    if score.get("task_id") != ident or score.get("judge_fingerprint") != judge.fingerprint:
                        raise RuntimeError("Fresh judge response ownership or fingerprint changed.")
                    folder = output / "curation/references" / ident
                    score_path = str((folder / "judge/judge.json").relative_to(output))
                    write_json(folder / "judge/judge.json", score)
                    record = {"origin": "fresh_v6_executed_reference", "render": renders[ident], "judge_path": score_path,
                        "parallel_execution_revision": PARALLEL_REVISION,
                        "repair": None, "legacy_source": binding}
                    target, final_render = eligible[ident], renders[ident]
                    if upgraded_grading and ident in repair_candidates:
                        initial_decision = assess_quality(score, weights[source_key(target)], policy, render=final_render)
                        if not initial_decision['accepted']:
                            candidate = repair_candidates[ident]
                            candidate_score = judge.score(_small_task(eligible[ident]), candidate['render']['frame_paths'],
                                folder/'regraded_repair', evidence_kind='executed', render=candidate['render'])
                            candidate_decision = assess_quality(candidate_score, weights[source_key(target)], policy, render=candidate['render'])
                            record['repair'] = {'historical_record': candidate['record'], 'decision': candidate_decision,
                                'render': candidate['render'], 'judge_path': str((folder/'regraded_repair/judge.json').relative_to(output))}
                            if candidate_decision['accepted']:
                                target, score, final_render = candidate['target'], candidate_score, candidate['render']
                                score_path = record['repair']['judge_path']
                    decision = admit(ident, record, target, score, final_render, score_path, from_legacy=True)
                    _health = judge_health.observe(ident, decision, score, final_render)
                    current_execution_health.observe(ident, decision, score, final_render)
                    print(f"[V6 reference] {len(manifest)}/{len(eligible)}; strict >90 accepted={len(accepted)}; {ident}: {decision['reason']}", flush=True)
                    if decision["status"] == "unknown":
                        print("[V6 excluded unknown] " + json.dumps({"task_id":ident,
                            "category":_health["category"], "judge_reason":_health["judge_reason"],
                            "validation_errors":_health["validation_errors"],
                            "generation_stops":_health["generation_stops"],
                            "quality_score_imputed":False, "admitted":False}, sort_keys=True), flush=True)
                offset += len(ids)
                _guard_blocked = recovery_canary.check()
                save("blocked_judge_technical_failure_rate" if _guard_blocked else "running")
                print(judge_health.console(), flush=True)
                log_batch(output / 'curation/parallel_throughput.jsonl', rows=len(ids),
                    seconds=time.perf_counter() - batch_started, torch=judge.torch,
                    measured_batch_ceiling=backend.effective_batch_size,
                    render_workers=render_ahead.workers,
                    scope_of_wall_time='render readiness, page judging, admissions and verified checkpoint',
                    completed_outcomes=len(manifest), remaining_outcomes=len(eligible)-len(manifest))
                if _guard_blocked:
                    raise RuntimeError(judge_health.failure_message())
        except BaseException:
            # Best effort on deterministic errors/interrupts, not a declaration of
            # remote durability. Retain local evidence even if this save fails.
            if pending_files or imported.pending:
                try: save("interrupted_fresh_curation")
                except Exception as checkpoint_error:
                    print('[checkpoint] Pending evidence remains local; interruption checkpoint failed: '
                          + str(checkpoint_error)[:500],flush=True)
            raise
        finally:
            if render_ahead is not None:
                render_ahead.close()
            if judge is not None:
                judge.close()
    if recovery_canary.finish():
        save("blocked_judge_technical_failure_rate")
        raise RuntimeError(judge_health.failure_message() + '; parallel recovery canary: ' + str(recovery_canary.state))
    if len(manifest) != len(eligible):
        save("blocked_incomplete_reference_coverage")
        raise RuntimeError("Not all eligible training representatives have a recorded reference outcome.")
    if len(accepted) < identity["minimum_train_examples"]:
        save("blocked_insufficient_strict_quality_data")
        raise RuntimeError("Too few examples passed strict weighted quality >90 after the full eligible pool was assessed; the threshold will not be lowered.")
    from v5_data import assert_disjoint
    assert_disjoint({"train": accepted, "dev": [row for row in tasks if row.get("partition") == "dev"],
        "test": [row for row in tasks if row.get("partition") == "test"]})
    return save("completed")

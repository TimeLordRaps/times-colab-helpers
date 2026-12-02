"""Durable visual substeps without changing the frozen scientific modules.

Only immutable, verified CampaignStore artifacts authorize reuse. An operation
returns to the original curation loop after its result and evidence are saved.
Runtime calibration is deliberately excluded. Unfinished generation cannot be
recovered by this result cache; it is not a token/KV-state checkpoint.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import v5_campaign as campaign
from v5_storage import atomic_json, _owned_path


SCHEMA = "rl43d-v5.1.1-curation-substep-cache.v1"
CACHE_ROOT = "curation/operation_cache/v1"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


class _CurateCache:
    def __init__(self, cfg, output, store, phase="curate"):
        self.cfg, self.output, self.store = cfg, Path(output).resolve(), store
        if Path(store.output).resolve() != self.output:
            raise RuntimeError("Curation cache store belongs to another output directory.")
        if not isinstance(cfg.get("campaign_hash"), str) or not cfg["campaign_hash"]:
            raise RuntimeError("Curation cache requires an explicit campaign identity.")
        if phase not in {"curate", "evaluate", "benchmark_judge"}:
            raise ValueError("Visual substep cache does not support phase " + str(phase))
        self.phase = phase
        self.cache_root = {"curate": CACHE_ROOT, "evaluate": "evaluation/operation_cache/v1",
                           "benchmark_judge": "stage_benchmarks/operation_cache/v1"}[phase]
        self.reader = campaign.VerifiedArtifacts(store, self.output)
        self.hits = {name: 0 for name in ("render", "score", "preview_batch", "repair")}
        self.saved = dict(self.hits)
        self.active = False

    def _relative(self, path):
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.output / candidate
        try:
            name = candidate.relative_to(self.output).as_posix()
        except ValueError as exc:
            raise RuntimeError("Curation cache path leaves the campaign directory.") from exc
        _owned_path(self.output, name, allow_directory=True)
        return name

    def _scope(self, folder):
        try:
            candidate = Path(folder)
            if not candidate.is_absolute():
                candidate = self.output / candidate
            candidate.relative_to(self.output)
        except (TypeError, ValueError):
            return False
        name = self._relative(candidate)
        if self.phase == "curate":
            return name.startswith("curation/references/") or name.startswith("curation/previews/")
        if self.phase == "evaluate":
            return name.startswith("evaluation/candidates/")
        return bool(re.fullmatch(r"stage_benchmarks/[0-9a-f]{64}/judgments/[^/]+/judge", name))

    @staticmethod
    def _fingerprint(component):
        value = getattr(component, "fingerprint", None)
        if not isinstance(value, str) or not value:
            raise RuntimeError("Curation substep requires a renderer/judge fingerprint.")
        return value

    def _frames(self, paths):
        result = []
        for path in paths:
            name = self._relative(path)
            self.reader.file(name)
            item = self.store.state["files"][name]
            result.append({"path": name, "sha256": item["sha256"], "size": item["size"]})
        return result

    def _record(self, kind, inputs):
        identity = {"schema": SCHEMA, "campaign_hash": self.cfg["campaign_hash"],
                    "phase": self.phase, "operation": kind, "inputs": inputs}
        return identity, self.output / self.cache_root / kind / (_hash(identity) + ".json")

    def _existing(self, kind, identity, path, validate):
        record = self.reader.json(path, None, required=False)
        if record is None:
            return None
        if not isinstance(record, dict) or record.get("identity") != identity or "result" not in record:
            raise RuntimeError("Verified curation operation has a different input identity.")
        validate(record["result"])
        self.hits[kind] += 1
        print("[resume substep] verified " + kind + " reused @ " + path.stem[:16], flush=True)
        return copy.deepcopy(record["result"])

    def _commit(self, kind, identity, path, result, evidence, validate):
        record = {"identity": copy.deepcopy(identity), "result": copy.deepcopy(result)}
        # Reject unsupported/nonfinite return data before claiming a saved result.
        _json(record)
        for supplied in evidence:
            self._relative(supplied)
            if not Path(supplied).exists():
                raise RuntimeError("Completed curation evidence is missing before persistence.")
        # Check the complete returned evidence before publishing an operation
        # record. This local overlay is never used to authorize a cache hit.
        files = dict(self.store.state.get("files", {}))
        for supplied in evidence:
            supplied = Path(supplied)
            for file in supplied.rglob("*") if supplied.is_dir() else [supplied]:
                name = self._relative(file)
                if file.is_file():
                    descriptor = {"size": file.stat().st_size, "sha256": campaign.sha256(file)}
                    previous = files.get(name)
                    if previous is not None and any(previous.get(key) != descriptor[key] for key in descriptor):
                        raise RuntimeError("A visual operation would overwrite changed verified evidence.")
                    files[name] = descriptor
        previous_reader = self.reader
        try:
            self.reader = campaign.VerifiedArtifacts(SimpleNamespace(state={"files": files}), self.output)
            validate(result)
        finally:
            self.reader = previous_reader
        atomic_json(path, record)
        receipt = self.store.save([path, *evidence], {}, "curation substep " + kind + " " + path.stem[:16])
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise RuntimeError("Curation substep publication was not verified.")
        committed = self.reader.json(path)
        if committed != record:
            raise RuntimeError("Committed curation operation differs from its completed result.")
        validate(committed["result"])
        self.saved[kind] += 1
        return copy.deepcopy(committed["result"])

    def _destination_free(self, path):
        # A different key must not overwrite evidence referenced by an earlier
        # operation. Scientific identity/input changes need a separate campaign.
        if self._relative(path) in self.store.state.get("files", {}):
            raise RuntimeError("Curation evidence already exists without this exact operation binding; refusing to overwrite verified work.")

    def render(self, original, engine, html, ident):
        try:
            candidate = Path(engine.output_dir)
            if not candidate.is_absolute():
                candidate = self.output / candidate
            candidate.relative_to(self.output)
        except (TypeError, ValueError):
            return original(engine, html, ident)
        name = self._relative(candidate)
        allowed = name == ("curation/renders" if self.phase == "curate" else "evaluation/renders")
        if self.phase == "benchmark_judge":
            allowed = bool(re.fullmatch(r"stage_benchmarks/[0-9a-f]{64}/renders", name))
        if not allowed or ident == "known_red_cube":
            return original(engine, html, ident)
        if not isinstance(html, str):
            raise RuntimeError("Curation render input must be the exact HTML text.")
        fingerprint = self._fingerprint(engine)
        identity, path = self._record("render", {"renderer_fingerprint": fingerprint,
            "html_sha256": hashlib.sha256(html.encode()).hexdigest(), "task_id": ident,
            "output_directory": name})

        def validate(result):
            campaign.verify_render_evidence(self.reader, result)
            if result.get("renderer_fingerprint") != fingerprint:
                raise RuntimeError("Cached render has a different renderer fingerprint.")
            if not result.get("html_path"):
                raise RuntimeError("Cached render lacks its exact input HTML.")
            input_path = self.reader.file(result["html_path"])
            if input_path.read_bytes().decode("utf-8") != html:
                raise RuntimeError("Cached render HTML differs from the requested document.")

        cached = self._existing("render", identity, path, validate)
        if cached is not None:
            return cached
        result = original(engine, html, ident)
        return self._commit("render", identity, path, result, campaign._record_paths(result), validate)

    def _judge_inputs(self, judge, task, frames, folder, evidence_kind, render):
        ready = getattr(judge, "_ready", None)
        if callable(ready):
            ready()
        return {"judge_fingerprint": self._fingerprint(judge), "task": copy.deepcopy(task),
                "frames": self._frames(frames), "output_directory": self._relative(folder),
                "evidence_kind": evidence_kind, "render": copy.deepcopy(render)}

    def _validate_score(self, result, folder, fingerprint, task, frames):
        saved = campaign.verify_judge_evidence(self.reader, Path(folder) / "judge.json", fingerprint)
        if saved != result or result.get("task_id") != task.get("task_id", task.get("id")):
            raise RuntimeError("Cached judgment differs from its result or task binding.")
        images = result.get("images", [])
        expected = {item["path"]: item["sha256"] for item in frames}
        for image in images:
            if expected.get(self._relative(image["path"])) != image["source_sha256"]:
                raise RuntimeError("Cached judgment includes an image outside its exact inputs.")

    def score(self, original, judge, task, frame_paths, output_dir, evidence_kind="preview", render=None):
        if not self._scope(output_dir):
            return original(judge, task, frame_paths, output_dir, evidence_kind=evidence_kind, render=render)
        frames = list(frame_paths)
        inputs = self._judge_inputs(judge, task, frames, output_dir, evidence_kind, render)
        identity, path = self._record("score", inputs)
        validate = lambda result: self._validate_score(result, output_dir,
            inputs["judge_fingerprint"], task, inputs["frames"])
        cached = self._existing("score", identity, path, validate)
        if cached is not None:
            return cached
        self._destination_free(Path(output_dir) / "judge.json")
        result = original(judge, task, frames, output_dir, evidence_kind=evidence_kind, render=render)
        return self._commit("score", identity, path, result, [Path(output_dir)], validate)

    def score_many(self, original, judge, requests):
        requests = list(requests)
        if self.phase != "curate" or not requests or not all(self._scope(item["output_dir"]) for item in requests):
            return original(judge, requests)
        inputs = [self._judge_inputs(judge, item["task"], list(item["frame_paths"]),
            item["output_dir"], "preview", None) for item in requests]
        if int(getattr(judge, "config", {}).get("preview_batch_size", 1)) > 1:
            if not getattr(judge, "preview_batch_calibration", {}).get("passed"):
                raise RuntimeError("Reusing preview scores still requires current-runtime batch calibration.")
        identity, path = self._record("preview_batch", {"ordered_requests": inputs})

        def validate(results):
            if not isinstance(results, list) or len(results) != len(requests):
                raise RuntimeError("Cached preview batch differs from its ordered request count.")
            for result, request, item in zip(results, requests, inputs):
                self._validate_score(result, request["output_dir"], item["judge_fingerprint"],
                                     request["task"], item["frames"])

        cached = self._existing("preview_batch", identity, path, validate)
        if cached is not None:
            return cached
        for request in requests:
            self._destination_free(Path(request["output_dir"]) / "judge.json")
        result = original(judge, requests)
        return self._commit("preview_batch", identity, path, result,
                            [Path(item["output_dir"]) for item in requests], validate)

    def repair(self, original, judge, task, original_html, frame_paths, feedback, output_dir):
        if self.phase != "curate" or not self._scope(output_dir):
            return original(judge, task, original_html, frame_paths, feedback, output_dir)
        frames = list(frame_paths)
        inputs = self._judge_inputs(judge, task, frames, output_dir, "teacher_repair", None)
        inputs.update(original_html=original_html, feedback=copy.deepcopy(feedback))
        identity, path = self._record("repair", inputs)

        def validate(result):
            saved = self.reader.json(Path(output_dir) / "teacher_repair.json")
            if saved != result:
                raise RuntimeError("Cached teacher result differs from its proposal record.")
            if result.get("teacher_fingerprint") != inputs["judge_fingerprint"]:
                raise RuntimeError("Cached teacher proposal has a different judge fingerprint.")
            if result.get("task_id") != task.get("task_id", task.get("id")):
                raise RuntimeError("Cached teacher proposal belongs to another task.")
            if result.get("source_html_sha256") != hashlib.sha256(original_html.encode()).hexdigest():
                raise RuntimeError("Cached teacher proposal has a different original HTML input.")
            for image in result.get("images", []):
                self.reader.file(image["path"], expected_sha256=image["source_sha256"])
                expected = {item["path"]: item["sha256"] for item in inputs["frames"]}
                if expected.get(self._relative(image["path"])) != image["source_sha256"]:
                    raise RuntimeError("Cached teacher proposal includes a different input image.")
            for key in ("raw_path", "html_path"):
                if result.get(key):
                    self.reader.file(result[key])
            if result.get("complete_html"):
                if not result.get("raw_path") or not result.get("html_path"):
                    raise RuntimeError("Cached complete teacher proposal lacks its raw/HTML evidence.")
                if self.reader.file(result["html_path"]).read_bytes().decode("utf-8") != result["html_code"]:
                    raise RuntimeError("Cached teacher HTML differs from the exact proposal.")
                if self.reader.file(result["raw_path"]).read_bytes().decode("utf-8") != result["raw_response"]:
                    raise RuntimeError("Cached teacher raw response differs from its proposal record.")

        cached = self._existing("repair", identity, path, validate)
        if cached is not None:
            return cached
        self._destination_free(Path(output_dir) / "teacher_repair.json")
        result = original(judge, task, original_html, frames, feedback, output_dir)
        return self._commit("repair", identity, path, result, [Path(output_dir)], validate)


@contextmanager
def install_curate_cache(cfg, output, store, *, phase="curate"):
    """Cache completed visual substeps; do not cache runtime calibration.

    The original loop retains candidate ordering, admission decisions, repair
    budget accounting, and committed-reference skipping. No model is loaded by
    installing this context manager. The optional evaluate/benchmark_judge
    phases enable render/judge reuse only; benchmark repairs are never added.
    """
    import v5_judge
    if getattr(campaign, "_durable_curate_cache_active", False):
        raise RuntimeError("A durable curation cache is already active in this worker.")
    cache = _CurateCache(cfg, output, store, phase)
    stage_module = None
    stage_original = None
    if phase == "benchmark_judge":
        import v5_stage_benchmark as stage_module
        stage_original = stage_module.render_checked
    cls = v5_judge.ExternalVisualJudge
    originals = (campaign.render_checked, cls.score, cls.score_many, cls.repair)
    campaign._durable_curate_cache_active = True
    campaign.render_checked = lambda engine, html, ident: cache.render(originals[0], engine, html, ident)
    if stage_module is not None:
        stage_module.render_checked = lambda engine, html, ident: cache.render(stage_original, engine, html, ident)
    cls.score = lambda judge, task, frame_paths, output_dir, evidence_kind="preview", render=None: cache.score(
        originals[1], judge, task, frame_paths, output_dir, evidence_kind, render)
    cls.score_many = lambda judge, requests: cache.score_many(originals[2], judge, requests)
    cls.repair = lambda judge, task, original_html, frame_paths, feedback, output_dir: cache.repair(
        originals[3], judge, task, original_html, frame_paths, feedback, output_dir)
    try:
        cache.active = True
        yield cache
    finally:
        campaign.render_checked, cls.score, cls.score_many, cls.repair = originals
        if stage_module is not None:
            stage_module.render_checked = stage_original
        campaign._durable_curate_cache_active = False
        cache.active = False

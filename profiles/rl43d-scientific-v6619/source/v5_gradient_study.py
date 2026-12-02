"""Durable post-baseline gradient study, isolated from the original campaign."""
from __future__ import annotations
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
import zipfile
import v5_student as student

SCHEMA = "rl43d-v5.1.1-post-sft-gradient-study.v1"
PHASES = ("gradient_prepare", "gradient_rubrics", "gradient_probes", "gradient_search",
          "gradient_arms", "gradient_audit_generate", "gradient_audit_judge",
          "gradient_confirmation_generate", "gradient_confirmation_judge", "gradient_publish")
BASELINE_GATES = ("curate", "train", "verify_export", "evaluate", "publish_dataset_final")
PUBLIC_SUFFIXES = frozenset({".json", ".jsonl", ".txt", ".log", ".html", ".png", ".jpg", ".jpeg", ".webp", ".csv", ".md"})
PUBLIC_PART_BYTES = 32 * 1024 * 1024


def _save(store, paths, protocol_hash, updates, label):
    return student.verified_receipt(store.save(paths, {"active_gradient_study": protocol_hash,
        "gradient_studies": {protocol_hash: updates}}, label))


def _baseline_policies(cfg, output, store):
    """Bind actual selected regular SFT weights, not the arbitrary latest adapter."""
    from v5_stage_benchmark import _policies
    all_policies = _policies(cfg, output, store)
    selected = [p for p in all_policies.values() if "sft_selected" in p.get("aliases", {})]
    if len(selected) != 1:
        raise RuntimeError("The gradient study requires one exact verified regular-SFT selection.")
    regular = copy.deepcopy(selected[0])
    alias = regular["aliases"]["sft_selected"]
    regular.update(policy_id="regular_sft", id="regular_sft", arm="regular_full_sft",
        seed=int(cfg["seed"]), training_steps=int(alias["global_step"]),
        budget_matched_to_short_arms=False, checkpoint_role="completed_regular_training_baseline")
    base = copy.deepcopy(all_policies["base"])
    base.update(policy_id="base", id="base", arm="untrained_base", seed=int(cfg["seed"]),
        training_steps=0, checkpoint_role="pinned_untrained_baseline")
    return {"base": base, "regular_sft": regular}


def _quality_rows(cfg, output, store):
    """Read scores from verified fresh judgments of the selected target version."""
    from v5_campaign import (VerifiedArtifacts, read_curated_training,
                             verify_judge_evidence, verify_render_evidence)
    from v5_data import quality_payload
    reader = VerifiedArtifacts(store, output)
    enriched = []
    for original in read_curated_training(cfg, output, store):
        row = copy.deepcopy(original)
        admission = row["quality_admission"]
        reference_path = admission["record_path"]
        reference = reader.json(reference_path)
        if reference.get("accepted_target_id") != row["task_id"]:
            raise RuntimeError("Selected-target quality evidence names another example.")
        item = reference if row["task_id"] == admission["original_id"] else reference.get("repair")
        if not isinstance(item, dict) or not item.get("judge_path"):
            raise RuntimeError("Selected target lacks a fresh visual-quality judgment.")
        verify_render_evidence(reader, item["render"])
        if item["render"].get("success") is not True:
            raise RuntimeError("An accepted gradient-study target lacks a successful fresh render.")
        score = verify_judge_evidence(reader, item["judge_path"], admission["judge_fingerprint"])
        parsed = quality_payload(score)
        row["fresh_quality_score100"] = parsed["quality_100"]
        row["quality_evidence"] = {"selected_target_id": row["task_id"],
            "original_id": admission["original_id"], "reference_path": reference_path,
            "reference_sha256": store.state["files"][reference_path]["sha256"],
            "judge_path": item["judge_path"],
            "judge_sha256": store.state["files"][item["judge_path"]]["sha256"],
            "judge_fingerprint": admission["judge_fingerprint"], "quality_100": parsed["quality_100"],
            "axes": parsed["axes"], "confidence": parsed["confidence"],
            "evidence_kind": "fresh_executed_selected_target",
            "frame_paths": list(item["render"].get("frame_paths", []))}
        enriched.append(row)
    return enriched


def prepare(cfg, output, store):
    """Preregister candidates, disjoint panels, source hashes and comparators."""
    from v5_campaign import VerifiedArtifacts
    from v5_gradient_protocol import build_protocol, preregister_study
    output = Path(output).resolve()
    missing = [name for name in BASELINE_GATES if store.state.get("phase_statuses", {}).get(name) != "completed"]
    if missing:
        raise RuntimeError("Regular training and its verified release/evaluation must finish first: " + ", ".join(missing))
    policies = _baseline_policies(cfg, output, store)
    definition = build_protocol(cfg, parent_campaign_hash=cfg["campaign_hash"], source_hashes=cfg["source_hashes"])
    definition["regular_sft_baseline"] = {
        "adapter_sha256": policies["regular_sft"]["adapter_sha256"],
        "checkpoint_commit_sha": policies["regular_sft"]["receipt"]["commit_sha"],
        "selected_step": policies["regular_sft"]["training_steps"],
        "selection": "original fixed-development-loss selection; no new test selection"}
    reader = VerifiedArtifacts(store, output)
    prior_id = store.state.get("active_gradient_study")
    if prior_id:
        if not re.fullmatch(r"[0-9a-f]{64}", str(prior_id)):
            raise RuntimeError("Invalid registered gradient-study identity.")
        prior = store.state.get("gradient_studies", {}).get(prior_id, {})
        manifest = reader.json(prior["manifest_path"], expected_sha256=prior["manifest_sha256"])
        from v5_gradient_protocol import validate_manifest
        validate_manifest(manifest)
        if manifest.get("protocol_hash") != prior_id or manifest.get("definition") != definition:
            raise RuntimeError("The registered gradient protocol or baseline changed. Saved work is retained; incompatible results will not be reused or silently replaced.")
        if prior.get("baseline_policies") != policies:
            raise RuntimeError("The registered regular-SFT comparator changed.")
        return {"status": "completed", "restored": True, "protocol_hash": prior_id,
                "manifest_path": prior["manifest_path"]}
    manifest = preregister_study(definition, _quality_rows(cfg, output, store),
        reader.json("data/tasks.json"), reader.json("data/benchmark_tasks.json"),
        dev_loss_tasks=reader.json("data/dev_loss_rows.json"))
    protocol_hash = manifest["protocol_hash"]
    if manifest["study_dir"] != "gradient_studies/" + protocol_hash:
        raise RuntimeError("Study directory is not bound to its registered protocol.")
    path = output / manifest["study_dir"] / "manifest.json"
    student.write_json(path, manifest)
    updates = {"schema": SCHEMA, "protocol_hash": protocol_hash,
        "manifest_path": path.relative_to(output).as_posix(), "manifest_sha256": student.file_sha256(path),
        "baseline_policies": policies, "status": "registered", "registered_at_unix": time.time(),
        "parent_campaign_hash": cfg["campaign_hash"],
        "publication_policy": "Keep the regular standalone full model; publish experimental comparisons and exact checkpoint identities separately."}
    _save(store, [path], protocol_hash, updates, "preregister post-SFT gradient study and untouched confirmation panel")
    print("[gradient study] Registered " + protocol_hash[:16] + "; 500 candidates, 64 accepted-pool controls; separate search and confirmation panels.", flush=True)
    return {"status": "completed", "restored": False, "protocol_hash": protocol_hash,
            "manifest_path": updates["manifest_path"]}


def load_manifest(cfg, output, store):
    result = prepare(cfg, output, store)
    from v5_campaign import VerifiedArtifacts
    state = store.state["gradient_studies"][result["protocol_hash"]]
    return VerifiedArtifacts(store, output).json(state["manifest_path"], expected_sha256=state["manifest_sha256"])


def mirror_evidence(output, store, protocol_hash=None):
    """Mirror compact reports; full evidence uses its separate chunked upload.

The original exporter has a 2-GiB limit. Never put an unbounded new study into
that legacy path and thereby block the ordinary campaign's next resume.
"""
    from v5_campaign import VerifiedArtifacts
    output = Path(output).resolve()
    protocol_hash = protocol_hash or store.state.get("active_gradient_study")
    if not protocol_hash:
        return {"status": "not_started", "files": 0}
    if not re.fullmatch(r"[0-9a-f]{64}", str(protocol_hash)):
        raise RuntimeError("Invalid gradient-study publication identity.")
    reader = VerifiedArtifacts(store, output)
    prefix = "gradient_studies/" + protocol_hash + "/"
    target_prefix = "evaluation/gradient_studies/" + protocol_hash + "/"
    paths, mapping, excluded = [], {}, []
    for name, evidence in sorted(list(store.state.get("files", {}).items())):
        if not name.startswith(prefix):
            continue
        if Path(name).name not in {"comparison_report.json", "comparison_report.md", "comparison_report.csv"}:
            continue
        if evidence["size"] > 8 * 1024 * 1024:
            excluded.append({"path": name, "reason": "full_report_in_chunked_study_snapshot"})
            continue
        if Path(name).suffix.lower() not in PUBLIC_SUFFIXES:
            excluded.append({"path": name, "reason": "model_or_optimizer_binary_or_nonpublic_type"})
            continue
        source = reader.file(name)
        target_name = target_prefix + name[len(prefix):]
        if target_name.endswith(".md"):
            target_name = target_name[:-3] + ".txt"
        target = output / target_name
        old = store.state.get("files", {}).get(target_name)
        if old and old.get("sha256") == evidence["sha256"]:
            reader.file(target_name, expected_sha256=evidence["sha256"])
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if student.file_sha256(target) != evidence["sha256"]:
                raise RuntimeError("Gradient evidence copy failed checksum verification.")
            paths.append(target)
        mapping[name] = {"path": target_name, "sha256": evidence["sha256"], "size": evidence["size"]}
    manifest = {"schema": SCHEMA, "protocol_hash": protocol_hash, "files": mapping,
        "excluded": excluded, "model_weights_included": False, "optimizer_tensors_included": False,
        "source_paths_preserved_by_mapping": True, "verified_artifacts_only": True,
        "full_study_evidence": store.state.get("gradient_studies", {}).get(protocol_hash, {}).get("evidence_publication"),
        "scope": "Compact reports only; the linked chunked snapshot contains the full protocol, scores, training evidence, generations, rubrics and images."}
    manifest_path = output / target_prefix / "evidence_manifest.json"
    raw = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    current = store.state.get("gradient_study_publication", {}).get(protocol_hash, {})
    if paths or current.get("manifest_content_sha256") != hashlib.sha256(raw).hexdigest():
        student.write_json(manifest_path, manifest)
        paths.append(manifest_path)
        student.verified_receipt(store.save(paths, {"gradient_study_publication": {protocol_hash: {
            "manifest_path": manifest_path.relative_to(output).as_posix(),
            "manifest_content_sha256": hashlib.sha256(raw).hexdigest(), "file_count": len(mapping)}}},
            "verified gradient-study evidence for reproducible dataset publication"))
    return {"status": "completed", "files": len(mapping), "manifest_path": manifest_path.relative_to(output).as_posix()}


def _publication_sources(store, protocol_hash):
    prefix = "gradient_studies/" + protocol_hash + "/"
    return {name: {"size": meta["size"], "sha256": meta["sha256"]}
            for name, meta in sorted(store.state.get("files", {}).items())
            if name.startswith(prefix) and Path(name).suffix.lower() in PUBLIC_SUFFIXES}


def pack_public_evidence(output, store, protocol_hash, folder):
    """Create a deterministic ZIP split into verified bounded transport pieces.

Complete long examples are preserved. There is no legacy 64-MiB per-evidence
file or 2-GiB aggregate cap on this separately identified archive publication.
"""
    from v5_campaign import VerifiedArtifacts
    from v5_dataset_release import _assert_no_credentials
    output, folder = Path(output).resolve(), Path(folder)
    reader = VerifiedArtifacts(store, output)
    sources = _publication_sources(store, protocol_hash)
    if not sources:
        raise RuntimeError("No verified gradient-study evidence is available to publish.")
    folder.mkdir(parents=True, exist_ok=True)
    archive_path = folder / "working_evidence.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for name, descriptor in sources.items():
            source = reader.file(name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = 0o600 << 16
            total = 0; digest = hashlib.sha256(); overlap = b""
            with source.open("rb") as handle, archive.open(info, "w", force_zip64=True) as target:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    _assert_no_credentials(overlap + block); overlap = block[-512:]
                    target.write(block); total += len(block); digest.update(block)
            if total != descriptor["size"] or digest.hexdigest() != descriptor["sha256"]:
                raise RuntimeError("Study evidence changed during publication packing.")
    parts = []; archive_hash = hashlib.sha256(); total = 0
    (folder / "parts").mkdir(exist_ok=True)
    with archive_path.open("rb") as handle:
        for number, block in enumerate(iter(lambda: handle.read(PUBLIC_PART_BYTES), b"")):
            checksum = hashlib.sha256(block).hexdigest()
            relative = "parts/" + checksum + ".part"
            (folder / relative).write_bytes(block)
            parts.append({"path": relative, "sha256": checksum, "size": len(block), "offset": total})
            total += len(block); archive_hash.update(block)
    archive_path.unlink()
    manifest = {"schema": SCHEMA, "protocol_hash": protocol_hash, "files": sources,
        "original_output_root": str(output), "file_count": len(sources),
        "source_bytes": sum(x["size"] for x in sources.values()),
        "source_fingerprint": student.json_sha256(sources),
        "archive": {"format": "ZIP", "sha256": archive_hash.hexdigest(), "size": total, "parts": parts},
        "model_weights_included": False, "optimizer_tensors_included": False,
        "reconstruction": "Concatenate verified ordered archive parts; then verify each indexed original ZIP member before writing it."}
    student.write_json(folder / "manifest.json", manifest)
    return manifest


RESTORE_SCRIPT = '''"""Restore exact public study evidence at an immutable dataset commit."""
import argparse, hashlib, json, pathlib, tempfile, zipfile
from huggingface_hub import hf_hub_download
p=argparse.ArgumentParser()
p.add_argument('--repo-id',required=True);p.add_argument('--revision',required=True)
p.add_argument('--manifest-path',required=True);p.add_argument('--output',required=True)
a=p.parse_args();root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
manifest_file=hf_hub_download(a.repo_id,a.manifest_path,repo_type='dataset',revision=a.revision)
m=json.loads(pathlib.Path(manifest_file).read_text());prefix=str(pathlib.PurePosixPath(a.manifest_path).parent)
with tempfile.TemporaryDirectory(prefix='study_restore_') as temporary:
 archive=pathlib.Path(temporary)/'evidence.zip';total=0;digest=hashlib.sha256()
 with archive.open('wb') as out:
  for part in m['archive']['parts']:
   f=pathlib.Path(hf_hub_download(a.repo_id,prefix+'/'+part['path'],repo_type='dataset',revision=a.revision))
   block=f.read_bytes()
   if len(block)!=part['size'] or total!=part['offset'] or hashlib.sha256(block).hexdigest()!=part['sha256']:raise RuntimeError('Archive piece mismatch')
   out.write(block);digest.update(block);total+=len(block)
 if total!=m['archive']['size'] or digest.hexdigest()!=m['archive']['sha256']:raise RuntimeError('Archive mismatch')
 with zipfile.ZipFile(archive) as z:
  if set(z.namelist())!=set(m['files']):raise RuntimeError('Archive file inventory differs')
  for name,entry in m['files'].items():
   target=root/name
   if target.is_symlink() or not target.resolve().is_relative_to(root):raise RuntimeError('Unsafe output path')
   target.parent.mkdir(parents=True,exist_ok=True)
   for parent in target.parents:
    if parent==root:break
    if parent.is_symlink():raise RuntimeError('Unsafe output symlink')
   pending=target.with_name(target.name+'.restoring')
   if pending.is_symlink():raise RuntimeError('Unsafe temporary symlink')
   total=0;digest=hashlib.sha256()
   with z.open(name) as source,pending.open('wb') as out:
    for block in iter(lambda:source.read(1024*1024),b''):out.write(block);digest.update(block);total+=len(block)
   if total!=entry['size'] or digest.hexdigest()!=entry['sha256']:raise RuntimeError('Evidence hash mismatch')
   pending.replace(target)
print('Verified and restored',len(m['files']),'evidence files. Model weights and optimizer tensors are separate.')
'''


def publish_evidence(cfg, output, store, protocol_hash=None):
    """Publish saved study sessions without repacking original dataset parquet."""
    import v5_dataset_release as dataset
    import v5_hub as hub
    output = Path(output).resolve()
    protocol_hash = protocol_hash or store.state.get("active_gradient_study")
    if not protocol_hash:
        return {"status": "not_started", "verified": False}
    fingerprint = student.json_sha256(_publication_sources(store, protocol_hash))
    prior = store.state["gradient_studies"][protocol_hash].get("evidence_publication", {})
    if prior.get("verified") is True and prior.get("source_fingerprint") == fingerprint:
        return prior
    binding = json.loads((output / dataset.BINDING_NAME).read_text())
    api, download, owner, repo = dataset._client(cfg)
    if binding.get("verified") is not True or binding.get("repo_id") != repo or binding.get("owner") != owner:
        raise RuntimeError("Gradient evidence destination lacks a verified dataset binding.")
    info, private, _ = dataset._remote(api, download, repo, owner)
    prefix = "experiments/" + cfg["run_id"] + "/gradient_studies/" + protocol_hash
    siblings = {hub._field(x, "rfilename"): x for x in (hub._field(info, "siblings") or [])}
    if "README.md" not in siblings:
        raise RuntimeError("The existing filtered dataset card is required before adding study evidence.")
    card_file = hub._retry(lambda: download(repo_id=repo, repo_type="dataset", filename="README.md", revision=hub._field(info, "sha")))
    card = hub._read_downloaded_metadata(card_file, size=hub._field(siblings["README.md"], "size"),
        limit=hub.MAX_METADATA_BYTES, name="README.md").decode("utf-8")
    temporary_root = output / "gradient_publication"; temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="publish_", dir=temporary_root) as temporary:
        folder = Path(temporary); content = folder / prefix
        inventory = pack_public_evidence(output, store, protocol_hash, content)
        (content / "restore_study_evidence.py").write_text(RESTORE_SCRIPT, encoding="utf-8")
        note = ["# Gradient utility and backtracking evidence", "", "Protocol: `" + protocol_hash + "`.", "",
            "This snapshot contains completed, checksum-verified study work. A partial snapshot is not a completed experiment or a quality claim.", "",
            "The manifest indexes original evidence paths, ordered archive pieces and SHA-256 checksums. The included restore script reconstructs exact files at an immutable dataset commit. The original output root is recorded for resolving paths inside logs and render records.", "",
            "Original SFT data and complete harness sources remain in this dataset's regular experiment snapshot. These archives add study registration, source quality and utility scores, training orders, losses, branch provenance, raw generations, rubrics, ratings and rendered images as they become available. Model weights and optimizer tensors are excluded.", "",
            "Use the exact model/data revisions and software contract for replication. Restoring public evidence does not restore a private optimizer checkpoint or promise bitwise GPU reproducibility.", ""]
        (content / "README.md").write_text("\n".join(note), encoding="utf-8")
        start = "<!-- RL43D_GRADIENT_" + protocol_hash + "_START -->"
        end = "<!-- RL43D_GRADIENT_" + protocol_hash + "_END -->"
        section = "\n\n" + start + "\n## Gradient utility and backtracking experiment\n\n" + \
            "A separately registered study compares random, visual-quality, temporary-update-selected and backtracked training from the pinned 9B base. " + \
            "Its archives preserve completed evidence across partial sessions; the presence of an archive does not imply the full study is complete.\n\n" + \
            "[Evidence guide](" + prefix + "/README.md) · [Checksum manifest](" + prefix + "/manifest.json)\n\n" + \
            "This snapshot contains **" + str(inventory["file_count"]) + " verified evidence files**. The original SFT configurations and full-model release remain separately identified.\n" + end + "\n"
        card = re.sub(re.escape(start) + r".*?" + re.escape(end), "", card, flags=re.S)
        (folder / "README.md").write_text(card.rstrip() + section, encoding="utf-8")
        expected = hub._inventory(folder)
        old = {hub._field(x, "rfilename"): x for x in (hub._field(info, "siblings") or [])}
        def identical(name, meta):
            remote = old.get(name)
            if remote is None or hub._field(remote, "size") != meta["size"]: return False
            lfs = hub._field(remote, "lfs")
            return (hub._field(lfs, "sha256") == meta["sha256"] and hub._field(lfs, "size") == meta["size"]) if lfs else hub._field(remote, "blob_id") == meta["git_blob_sha1"]
        changed = [name for name, meta in sorted(expected.items()) if not identical(name, meta)]
        revision = hub._field(info, "sha")
        for index in range(0, len(changed), 128):
            subset = {name: expected[name] for name in changed[index:index + 128]}
            revision = hub._upload_verified(api, download, repo, folder, subset,
                message="Save verified gradient-study evidence " + protocol_hash[:16], previous_info=info,
                repo_type="dataset", require_private=private, delete_names=())
            info = hub._retry(lambda: api.repo_info(repo_id=repo, repo_type="dataset", revision=revision, files_metadata=True))
        hub._verify_files(api, download, repo, revision, expected,
            allowed_extras={hub._field(x, "rfilename") for x in (hub._field(info, "siblings") or [])},
            repo_type="dataset", require_private=private)
        receipt = {"schema": SCHEMA, "status": "GRADIENT_EVIDENCE_VERIFIED", "verified": True,
            "repo_id": repo, "repo_type": "dataset", "commit_sha": revision,
            "manifest_path": prefix + "/manifest.json", "manifest_sha256": student.file_sha256(content / "manifest.json"),
            "source_fingerprint": fingerprint, "source_file_count": inventory["file_count"],
            "source_bytes": inventory["source_bytes"], "archive_parts": len(inventory["archive"]["parts"]),
            "observed_private": private, "verified_at_unix": time.time(),
            "model_weights_included": False, "optimizer_tensors_included": False}
    path = output / "gradient_publication" / protocol_hash / "dataset_evidence_receipt.json"
    student.write_json(path, receipt)
    _save(store, [path], protocol_hash, {"evidence_publication": receipt}, "verified incremental study dataset receipt")
    print("[dataset] GRADIENT_EVIDENCE_VERIFIED " + repo + " @ " + revision, flush=True)
    return receipt


def publish(cfg, output, store, manifest):
    from v5_gradient_evaluation import build_reports
    report = build_reports(cfg, output, store, manifest)
    if report.get("status") != "completed":
        raise RuntimeError("The full registered gradient comparison is not complete; publication cannot mark the study finished.")
    receipt = publish_evidence(cfg, output, store, manifest["protocol_hash"])
    mirror = mirror_evidence(output, store, manifest["protocol_hash"])
    student.verified_receipt(receipt)
    _save(store, [], manifest["protocol_hash"], {"dataset_publication": receipt},
          "retain verified gradient-study dataset publication receipt")
    return {"status": "completed", "protocol_hash": manifest["protocol_hash"],
            "dataset_receipt": receipt, "evidence": mirror, "report": report}


def run_phase(cfg, output, store, phase):
    if phase not in PHASES:
        raise ValueError("Unknown gradient-study phase: " + str(phase))
    if phase == "gradient_prepare":
        result = prepare(cfg, output, store)
        protocol_hash = result["protocol_hash"]
        previous = store.state["gradient_studies"][protocol_hash].get("phases", {}).get(phase, {})
        if previous.get("status") == "completed":
            from v5_campaign import VerifiedArtifacts
            restored = VerifiedArtifacts(store, output).json(previous["report_path"], expected_sha256=previous["report_sha256"])
            return {**restored, "restored": True}
    else:
        manifest = load_manifest(cfg, output, store)
        protocol_hash = manifest["protocol_hash"]
        previous = store.state["gradient_studies"][protocol_hash].get("phases", {}).get(phase, {})
        if previous.get("status") == "completed":
            from v5_campaign import VerifiedArtifacts
            restored = VerifiedArtifacts(store, output).json(previous["report_path"], expected_sha256=previous["report_sha256"])
            return {**restored, "restored": True}
        registered = store.state["gradient_studies"][protocol_hash].get("phases", {})
        missing = [name for name in PHASES[:PHASES.index(phase)] if registered.get(name, {}).get("status") != "completed"]
        if missing:
            raise RuntimeError("Gradient-study prerequisites are incomplete: " + ", ".join(missing))
        if phase == "gradient_rubrics":
            from v5_gradient_evaluation import run_rubrics
            result = run_rubrics(cfg, output, store, manifest)
        elif phase in {"gradient_probes", "gradient_search", "gradient_arms"}:
            import v5_gradient_student as learner
            result = {"gradient_probes": learner.run_probes, "gradient_search": learner.run_search,
                      "gradient_arms": learner.run_arms}[phase](cfg, output, store, manifest)
        elif phase.endswith("_generate"):
            from v5_gradient_evaluation import run_generation
            result = run_generation(cfg, output, store, manifest,
                mode="audit" if phase == "gradient_audit_generate" else "confirmation")
        elif phase.endswith("_judge"):
            from v5_gradient_evaluation import run_judging
            result = run_judging(cfg, output, store, manifest,
                mode="audit" if phase == "gradient_audit_judge" else "confirmation")
        else:
            result = publish(cfg, output, store, manifest)
    if not isinstance(result, dict) or not isinstance(result.get("status"), str):
        raise RuntimeError("Gradient worker returned no explicit phase outcome.")
    result = {**result, "phase": phase, "protocol_hash": protocol_hash, "schema": SCHEMA}
    path = Path(output) / "gradient_studies" / protocol_hash / "phases" / (phase + ".json")
    student.write_json(path, result)
    status = "completed" if phase == PHASES[-1] and result["status"] == "completed" else "running"
    if result["status"] != "completed":
        status = result["status"]
    _save(store, [path], protocol_hash, {"status": status, "last_phase": phase,
        "phases": {phase: {"status": result["status"], "report_path": path.relative_to(Path(output)).as_posix(),
                           "report_sha256": student.file_sha256(path)}}}, "gradient-study " + phase + " outcome")
    return result


def summary(output):
    path = Path(output) / "campaign_state.json"
    state = json.loads(path.read_text()) if path.is_file() else {}
    ident = state.get("active_gradient_study")
    study = state.get("gradient_studies", {}).get(ident, {})
    phases = study.get("phases", {})
    completed = all(phases.get(name, {}).get("status") == "completed" for name in PHASES)
    last = state.get("last_phase_result", {})
    observed_status = study.get("status", "not_started")
    observed_phase = study.get("last_phase")
    if last.get("phase") in PHASES and last.get("status", "").startswith(("failed", "blocked")):
        observed_status = last["status"]
        observed_phase = last["phase"]
    return {"schema": SCHEMA, "protocol_hash": ident,
        "status": "completed" if completed else observed_status,
        "completed": completed, "phases": copy.deepcopy(phases),
        "manifest_path": study.get("manifest_path"), "last_phase": observed_phase,
        "dataset_publication": study.get("dataset_publication"),
        "evidence_publication": study.get("evidence_publication"),
        "regular_full_model_preserved": True, "experimental_winner_automatically_deployed": False,
        "claim_scope": "Conditional comparison under this learner, data pool, search budget and held-out panel; not proof of globally best gradients."}


@contextmanager
def install_reporting():
    """Extend reporting in a bounded scope, without editing original sources."""
    import v5_campaign as campaign
    import v5_model_card as cards
    original_report, original_card = campaign.build_report, cards.build_model_card

    def augmented_report(cfg, output, session=None):
        report = original_report(cfg, output, session)
        if not cfg.get("gradient_study", {}).get("enabled"):
            return report
        evidence = summary(output)
        baseline_done = all(report.get("phase_statuses", {}).get(name) == "completed" for name in BASELINE_GATES)
        report["regular_baseline_status"] = "completed" if baseline_done else report["status"]
        report["gradient_study"] = evidence
        if report["status"] == "completed" and not evidence["completed"]:
            report["status"] = "partial_time_budget"
        report["facts"]["post_sft_gradient_study_enabled"] = True
        report["facts"]["experimental_winner_automatically_deployed"] = False
        student.write_json(Path(output) / "RUN_REPORT.json", report)
        text_path = Path(output) / "RUN_REPORT.txt"
        text = text_path.read_text(encoding="utf-8")
        text = re.sub(r"(?m)^Status: .*", "Status: " + report["status"], text, count=1)
        text += "\n\nPOST-SFT GRADIENT STUDY\n" + json.dumps(evidence, indent=2, ensure_ascii=False) + "\n"
        text_path.write_text(text, encoding="utf-8")
        return report

    def augmented_card(config, binding, output, *args, **kwargs):
        card = original_card(config, binding, output, *args, **kwargs)
        if not config.get("gradient_study", {}).get("enabled"):
            return card
        observed = summary(output)
        lines = ["", "## Post-training data-selection study", "",
            "The default download remains the verified standalone regular-SFT model. A separately identified experiment compares random selection, visual-quality selection, temporary-update utility, and backtracked update ordering from the same pinned base.", "",
            "Study status: **" + observed["status"] + "**. Protocol: `" + str(observed["protocol_hash"] or "not registered") + "`.", "",
            "Search uses separate development examples. A fresh confirmation panel is evaluated after all training paths are frozen; its results do not select a deployed model. The 500-example reference and regular multi-epoch baseline have larger training budgets than the short comparison arms. Actual optimizer updates, token presentations and search costs are reported separately.", "",
            "Scores measure this frozen judge's assessment of rendered outputs. Invalid judgments and infrastructure failures remain unknown. This study does not prove globally optimal gradients or improved image understanding.", "",
            "The filtered dataset's experiment evidence contains the preregistered protocol, exact example IDs and scores, selection records, generations, rendered frames, rubric judgments and comparison reports. Experimental optimizer states and adapters remain in the verified recovery cache; they are separate from the default full-model release.", ""]
        publication = observed.get("evidence_publication") or {}
        if publication.get("verified") is True:
            link = "https://huggingface.co/datasets/" + publication["repo_id"] + "/blob/" + publication["commit_sha"] + "/" + publication["manifest_path"]
            lines[-2] = "The [verified dataset evidence snapshot](" + link + ") contains " + str(publication["source_file_count"]) + " completed evidence files. It preserves the protocol, scores, selections, generations, frames and judgments available at that commit; stages still pending have no invented results. Experimental optimizer states and adapters remain in the recovery cache, separately from the default full-model release."
        else:
            lines[-2] = "Study evidence publication has not yet been verified. Completed baseline data and model receipts remain separate; the study is not presented as an uploaded or finished comparison."
        # Include only the compact measured confirmation comparisons on the card.
        state_path = Path(output) / "campaign_state.json"
        state = json.loads(state_path.read_text()) if state_path.is_file() else {}
        name = "gradient_studies/" + str(observed["protocol_hash"]) + "/evaluation/comparison_report.json"
        meta = state.get("files", {}).get(name)
        path = Path(output) / name
        if meta and path.is_file() and path.stat().st_size == meta["size"] and student.file_sha256(path) == meta["sha256"]:
            comparison = json.loads(path.read_text())
            primary = comparison.get("primary_result", {})
            if primary.get("statement"):
                lines += ["**Primary result.** " + primary["statement"], ""]
            rows = comparison.get("modes", {}).get("confirmation", {}).get("comparisons", [])
            if rows:
                lines += ["### Recorded confirmation comparisons", "", "| Comparison | Coverage status | Complete tasks / required | Paired quality change | 95% task bootstrap interval |", "|---|---|---:|---:|---|"]
                for row in rows:
                    if row.get("contextual_unmatched_dose"): continue
                    q = row["quality"]; interval = q.get("confidence_interval"); delta = q.get("paired_mean_delta")
                    label = str(row["group"]).replace("|", "/")
                    lines.append("| " + label + " | " + str(q.get("status", "unknown")) + " | " + str(q["complete_tasks"]) + "/" + str(q["registered_tasks"]) + "; required " + str(q.get("minimum_complete_tasks", "unknown")) + " | " + ("unknown" if delta is None else f"{delta:+.3f}") + " | " + ("unavailable" if interval is None else f"[{interval[0]:+.3f}, {interval[1]:+.3f}]") + " |")
                lines += ["", "Read complete-task counts alongside the intervals. Unknown or invalid pairs are not scored as zero. Secondary comparisons are exploratory and their intervals are not corrected for multiple comparisons.", ""]
        return card.rstrip() + "\n" + "\n".join(lines)

    campaign.build_report, cards.build_model_card = augmented_report, augmented_card
    try:
        yield
    finally:
        campaign.build_report, cards.build_model_card = original_report, original_card


def show_report(cfg, output):
    from IPython.display import Markdown, display
    from v5_campaign import VerifiedArtifacts
    from v5_storage import CampaignStore
    display(Markdown("## Gradient utility and backtracking comparison"))
    observed = summary(output)
    if not observed["protocol_hash"]:
        display(Markdown("**Not started.** Filtration, regular training and its verified release comparison run first. Their saved progress is reused on the next Run all."))
        return observed
    store = CampaignStore(cfg, output, restore=False)
    state = json.loads((Path(output) / "campaign_state.json").read_text())
    store._validate_state(state)
    store.state = state
    reader = VerifiedArtifacts(store, output)
    prefix = "gradient_studies/" + observed["protocol_hash"] + "/"
    display(Markdown("Study status: **" + observed["status"] + "**. Protocol: `" + observed["protocol_hash"][:16] + "`."))
    displayed = False
    for name in sorted(state.get("files", {})):
        if name.startswith(prefix) and name.endswith(("comparison_report.md", "study_report.md")):
            display(Markdown(reader.file(name).read_text(encoding="utf-8")))
            displayed = True
    if not displayed:
        names = [name for name, value in observed["phases"].items() if value.get("status") == "completed"]
        display(Markdown("Completed phases: " + ", ".join(names) + ". Results are reported after their required measurements are saved and verified."))
    return observed

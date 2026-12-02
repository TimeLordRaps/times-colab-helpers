"""Evidence-bound Hugging Face cards for the native full-parameter V6 release.

No remote writes. Legacy V5 source remains unchanged. Front matter follows
https://huggingface.co/docs/hub/model-cards and the canonical datasetcard.md
schema in huggingface/hub-docs. A complete native checkpoint alone does not
prove full-parameter training; the training and independent reload receipts do.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re

MODEL_ID = 'TimeLordRaps/Qwen3.5-9B-3D-AGENT'
BASE_ID = 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B'
BASE_REVISION = '1f09ddcc1a0ea45751ae0dfe2af20d533168c46f'
DATASET_ID = 'TimeLordRaps/ThreeJS-3D-Scenes-Filtered'
SOURCE_ID = 'ccore/ThreeJS-3D-Scenes'
SOURCE_REVISION = '103af5209f88ce1db0c409593513639a44b6e39c'
CARD_SCHEMA = 'rl43d-v6-release-card.v1'
SHA256 = re.compile(r'^[a-f0-9]{64}$')
COMMIT = re.compile(r'^[a-f0-9]{40}(?:[a-f0-9]{24})?$')


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    temporary = path.with_name(path.name + '.tmp'); temporary.write_text(text, encoding='utf-8'); temporary.replace(path)
    return str(path)


def _scalar(value):
    # JSON scalar spelling is a strict subset of YAML and safely quotes all text.
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _yaml(value, indent=0):
    lines = []; pad = ' ' * indent
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(pad + str(key) + ':'); lines.extend(_yaml(item, indent + 2))
            else: lines.append(pad + str(key) + ': ' + _scalar(item))
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                nested = _yaml(item, indent + 2); lines.append(pad + '- ' + nested[0].lstrip()); lines.extend(nested[1:])
            else: lines.append(pad + '- ' + _scalar(item))
    return lines


def _frontmatter(metadata):
    return '---\n' + '\n'.join(_yaml(metadata)) + '\n---\n\n'


def _cell(value):
    if value is None: return 'Not recorded'
    if isinstance(value, bool): return 'Yes' if value else 'No'
    if isinstance(value, (dict, list)): value = json.dumps(value, ensure_ascii=False)
    return str(value).replace('|', '\\|').replace('\n', ' ')


def _table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(_cell(x) for x in row) + ' |' for row in rows])


def _short(value):
    return '`' + str(value) + '`' if value else 'Not recorded'


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def verify_training_evidence(training, export):
    """Reject adapter, zero-update, mismatched, incomplete, and unverified receipts."""
    t, e = dict(training or {}), dict(export or {})
    if t.get('schema') != 'rl43d-full-parameter-training-receipt.v1' or t.get('verified') is not True:
        raise ValueError('A verified native full-parameter training receipt is required.')
    if t.get('method') != 'full_parameter' or t.get('adapter_training') is not False:
        raise ValueError('Adapter training and adapter merging cannot support this model card.')
    if t.get('status') not in {'completed', 'early_stopped'} or type(t.get('optimizer_steps')) is not int or t['optimizer_steps'] <= 0:
        raise ValueError('Completed positive-step training is required.')
    if t.get('model_revision') != BASE_REVISION:
        raise ValueError('The trained base revision differs from the requested pinned base.')
    audit = t.get('parameter_audit', {})
    native, enabled = audit.get('native_parameter_count'), audit.get('trainable_parameter_count')
    if (type(native) is not int or native <= 0 or enabled != native or
            audit.get('all_native_parameters_optimizer_enabled') is not True or
            audit.get('optimizer_parameter_coverage_verified') is not True or
            audit.get('frozen_parameter_tensor_count') != 0):
        raise ValueError('The native optimizer parameter audit is incomplete.')
    for key in ('checkpoint_sha256', 'training_identity_sha256', 'parameter_update_evidence_sha256'):
        if not SHA256.fullmatch(str(t.get(key, ''))): raise ValueError('Missing training evidence hash: ' + key)
        if e.get(key) != t[key]: raise ValueError('Export/training identity mismatch: ' + key)
    if (e.get('verified') is not True or e.get('standalone_reload_verified') is not True or
            e.get('full_weight_files_verified') is not True or e.get('method') != 'full_parameter' or
            e.get('adapter_training') is not False or e.get('requires_peft_to_load') is not False):
        raise ValueError('Independently reloaded full native export is required.')
    if e.get('model_id') != BASE_ID or e.get('base_revision') != BASE_REVISION:
        raise ValueError('Export base lineage mismatch.')
    return True


def _metric_rows(benchmark):
    rows = []
    for suite_id, suite in (benchmark or {}).get('suites', {}).items():
        for name, metric in suite.get('metrics', {}).items():
            if not isinstance(metric, dict): continue
            if not any(_number(metric.get(key)) for key in ('base', 'candidate', 'delta')): continue
            interval = metric.get('delta_ci95', metric.get('candidate_ci95'))
            rows.append([suite_id, name.replace('_', ' '), metric.get('base'), metric.get('candidate'),
                         metric.get('delta'), metric.get('n'), interval])
    return rows


def _model_index(benchmark):
    # Keep each evaluation's actual dataset lineage. New .eval_results files
    # require a registered Hub Benchmark; no registration or badge is invented.
    if not benchmark or benchmark.get('verified') is not True: return None
    results = []
    for suite_id, suite in benchmark.get('suites', {}).items():
        if suite.get('status') != 'completed': continue
        metrics = []
        for key, metric in suite.get('metrics', {}).items():
            if isinstance(metric, dict) and _number(metric.get('candidate')):
                metrics.append({'type': suite_id + '/' + key, 'name': key.replace('_', ' '), 'value': metric['candidate']})
        if not metrics: continue
        general = suite_id == 'general-code-retention-v1'
        dataset = suite.get('dataset', {}) if general else {}
        results.append({'task': {'type': 'text-generation', 'name': suite_id},
            'dataset': {'type': dataset.get('repo_id', DATASET_ID),
                'name': 'HumanEvalPack JavaScript test' if general else 'Three.js component-disjoint test panel',
                'args': {'protocol_sha256': benchmark.get('protocol_sha256'),
                         'candidate_commit_sha': benchmark.get('candidate_commit_sha'),
                         **({'revision': dataset.get('revision'), 'config': 'js', 'split': 'test'} if general else {})}},
            'metrics': metrics})
    return [{'name': MODEL_ID.rsplit('/', 1)[1], 'results': results}] if results else None



def verify_benchmark_evidence(benchmark, export):
    """Validate claimed completion and exact checkpoint linkage; pending is valid."""
    if not benchmark: return False
    claims_complete = benchmark.get('status') == 'completed' or benchmark.get('verified') is True
    if not claims_complete: return False
    if benchmark.get('schema') != 'rl43d-v6-benchmark-suite.v1' or benchmark.get('status') != 'completed' or benchmark.get('verified') is not True:
        raise ValueError('Benchmark completion requires the actual completed V6 suite receipt.')
    if benchmark.get('held_out_test_verified') is not True:
        raise ValueError('Benchmark held-out test integrity is not verified.')
    if (benchmark.get('base_model_id'), benchmark.get('base_model_revision')) != (BASE_ID, BASE_REVISION):
        raise ValueError('Benchmark base identity mismatch.')
    if benchmark.get('candidate_repo_id') != MODEL_ID or not COMMIT.fullmatch(str(benchmark.get('candidate_commit_sha', ''))):
        raise ValueError('Benchmark candidate must identify the exact native model commit.')
    if benchmark.get('candidate_storage_backend') == 'google_drive':
        from v6_drive_release import REVISION_KIND
        if (benchmark.get('candidate_revision_kind') != REVISION_KIND
                or not SHA256.fullmatch(str(benchmark.get('candidate_commit_sha', '')))):
            raise ValueError('Drive benchmark candidate has an inconsistent manifest revision namespace.')
    for key in ('protocol_sha256', 'task_manifest_sha256', 'candidate_inference_artifact_sha256', 'full_evidence_inventory_sha256'):
        if not SHA256.fullmatch(str(benchmark.get(key, ''))): raise ValueError('Missing benchmark evidence digest: ' + key)
    files = export.get('files')
    if not isinstance(files, dict) or not files or _hash(files) != benchmark['candidate_inference_artifact_sha256']:
        raise ValueError('Benchmarked inference bytes differ from the verified exported checkpoint.')
    required = ('threejs-heldout-v1', 'threejs-visual-paired-v1', 'general-code-retention-v1')
    if set(benchmark.get('required_suites', [])) != set(required):
        raise ValueError('The benchmark receipt does not require all release suites.')
    for suite_id in required:
        suite = benchmark.get('suites', {}).get(suite_id, {})
        if suite.get('status') != 'completed' or type(suite.get('n')) is not int or suite['n'] <= 0 or not SHA256.fullmatch(str(suite.get('artifact_sha256', ''))):
            raise ValueError('Incomplete or unbound required benchmark: ' + suite_id)
    evidence = benchmark.get('full_evidence_inventory')
    if not isinstance(evidence, list) or not evidence or _hash(evidence) != benchmark['full_evidence_inventory_sha256']:
        raise ValueError('Benchmark evidence inventory is absent or changed.')
    for item in evidence:
        if not item.get('path') or not SHA256.fullmatch(str(item.get('sha256', ''))) or type(item.get('size_bytes')) is not int or item['size_bytes'] < 0:
            raise ValueError('Invalid benchmark evidence inventory entry.')
    results_revision = benchmark.get('results_commit_sha')
    if results_revision is not None and not COMMIT.fullmatch(str(results_revision)):
        raise ValueError('Benchmark result publication must identify an immutable commit.')
    return True


def build_model_card(config, training, export, dataset_manifest, benchmark=None,
                     *, publication=None, gradient_report=None):
    """Return (markdown, metadata, provenance); verify before claiming full FT.

    benchmark may be pending. Pending quality evidence is never displayed as a
    score. Publication is optional while preparing the initial weights commit.
    """
    verify_training_evidence(training, export)
    cfg = dict(config); publication = dict(publication or {}); benchmark = dict(benchmark or {})
    audit = training['parameter_audit']; source = (dataset_manifest or {}).get('source', {})
    model_revision = publication.get('commit_sha'); dataset_revision = publication.get('dataset_commit_sha')
    if source.get('dataset_id') != SOURCE_ID or source.get('revision') != SOURCE_REVISION:
        raise ValueError('Model card dataset lineage must match the verified pinned source.')
    if dataset_revision is not None and not COMMIT.fullmatch(str(dataset_revision)):
        raise ValueError('Dataset publication must use an immutable commit.')
    if model_revision is not None and not COMMIT.fullmatch(str(model_revision)):
        raise ValueError('Model publication must use an immutable commit, not a branch.')
    complete = verify_benchmark_evidence(benchmark, export)
    metadata = {'license': 'mit', 'language': ['en'], 'library_name': 'transformers',
                'pipeline_tag': 'image-text-to-text', 'base_model': BASE_ID,
                'base_model_relation': 'finetune', 'datasets': [DATASET_ID],
                'tags': ['qwen3_5', 'threejs', '3d', 'code', 'full-fine-tuning', 'text-to-3d', 'safetensors']}
    index = _model_index(benchmark) if complete else None
    if index: metadata['model-index'] = index
    status = 'Full parameter training and standalone reload verified; required benchmark execution complete.' if complete else (
        'Full parameter training and standalone reload verified. Benchmark results are pending or incomplete; no quality claim is made by this status.')
    lineage = _table(['Artifact', 'Repository', 'Immutable revision'], [
        ['Immediate base model', f'[{BASE_ID}](https://huggingface.co/{BASE_ID})', BASE_REVISION],
        ['Training dataset', f'[{DATASET_ID}](https://huggingface.co/datasets/{DATASET_ID})', dataset_revision],
        ['Original source dataset', f'[{SOURCE_ID}](https://huggingface.co/datasets/{SOURCE_ID})', source.get('revision', SOURCE_REVISION)],
        ['Verified inference snapshot', f'[{MODEL_ID}](https://huggingface.co/{MODEL_ID})', model_revision]])
    training_rows = [
        ['Training method', 'Native full parameter supervised fine-tuning'],
        ['Native / optimizer-enabled parameters', f"{audit['native_parameter_count']:,} / {audit['trainable_parameter_count']:,}"],
        ['Frozen parameter tensors', audit['frozen_parameter_tensor_count']],
        ['Completed optimizer steps', training['optimizer_steps']], ['Selected checkpoint step', training.get('selected_step')],
        ['Training completion reason', training['status']], ['Learner weight precision', cfg.get('precision', 'bfloat16')],
        ['Optimizer', cfg.get('optimizer', 'adamw8bit')], ['Peak learning rate', cfg.get('sft_learning_rate')],
        ['Learning-rate floor', cfg.get('sft_min_learning_rate')], ['Epoch ceiling', cfg.get('sft_epochs')],
        ['Gradient accumulation', cfg.get('gradient_accumulation_steps')], ['Seed', cfg.get('seed')],
        ['Configured token ceiling', cfg.get('max_seq_length')],
        ['Largest successfully trained complete sequence', training.get('maximum_successfully_trained_sequence_tokens')],
        ['Training targets truncated', training.get('truncated')],
        ['Initial / selected development NLL', [training.get('initial_dev_nll'), training.get('selected_dev_nll')]],
        ['Training corpus fingerprint', training.get('corpus_fingerprint')]]
    metrics = _metric_rows(benchmark) if complete else []
    result_text = _table(['Suite', 'Metric', 'Base', 'Fine-tune', 'Paired delta', 'N', '95% interval'], metrics) if metrics else (
        'No completed benchmark scores are available in this snapshot. Pending, invalid, and missing observations remain missing; they are never represented as zero.')
    suite_rows = [[name, item.get('status'), item.get('n'), item.get('coverage'), item.get('artifact_sha256')]
                  for name, item in benchmark.get('suites', {}).items()]
    suite_text = _table(['Suite', 'State', 'Tasks', 'Coverage', 'Evidence SHA-256'], suite_rows) if suite_rows else 'Benchmark suite execution is pending.'
    revision_arg = repr(model_revision) if model_revision else '"<immutable model commit from the Files and versions tab>"'
    text = f'''# MiMo-V2.6-Distill-Qwen-9B 3D Agent

**Release status:** {status}

A full parameter fine-tune of MiMo-V2.6-Distill-Qwen-9B for generating complete, self-contained Three.js scene documents from natural-language specifications. The supervised targets retain the source reasoning and scene code. The repository contains standalone native Transformers weights and the corresponding tokenizer and processor.

## Model identity and provenance

{lineage}

Hugging Face lineage is encoded in the YAML header with `base_model` and `base_model_relation: finetune`. The training dataset links its own upstream source through `source_datasets`. Immutable revisions, transformation evidence, and exact file digests are also recorded in `provenance.json`.

The inference revision above identifies the actual weight snapshot. Publishing measured results and this completed card can create a later repository commit with the same byte-identical inference files; the publication receipt verifies that relationship.

## Intended use

Use the model to draft browser-based 3D scenes, build research prototypes, or study code generation, visual adherence, and full parameter adaptation. Review generated code and execute it in an isolated rendering environment. Benchmark observations describe the fixed evaluation protocol and do not establish reliability for every scene, browser, interaction, or deployment.

The model retains the upstream multimodal architecture and processor. This release trains on text and code: it has no pixel-conditioned training supervision and makes no new claim about image understanding. All native floating parameters are optimizer-enabled; vision tensors may receive no gradients when the objective supplies no images.

## Training data

The corpus is derived from [{SOURCE_ID}](https://huggingface.co/datasets/{SOURCE_ID}). Source rows, original code, generated or repaired code, quality decisions, renderer evidence, and training exposure are distinguished in the dataset audit configuration. Only accepted training records enter optimization. Development records are used for checkpoint selection; the held-out test panel is excluded from training and selection.

Read the [dataset card](https://huggingface.co/datasets/{DATASET_ID}) for the actual quality thresholds, split counts, exclusions, and teacher attribution. These fields are generated from the release manifest rather than inferred from the dataset title.

## Training procedure

{_table(['Setting or observation', 'Value'], training_rows)}

The native parameter audit verifies optimizer coverage, absence of frozen native parameters, and absence of PEFT adapter parameters. A separately hashed update audit verifies actual native parameter changes. BF16 learner weights and quantized optimizer state are distinct: the optimizer's state representation does not make this a quantized or adapter-trained model.

Complete training examples are preserved. The configured context ceiling is a limit, not a claim that every example at that length fits the accelerator. The largest observed successful sequence length is reported above. Development NLL selects the checkpoint; held-out benchmark results do not select it.

## Evaluation

{result_text}

### Evaluation coverage and evidence

{suite_text}

The candidate and pinned base use the same frozen prompts, seeds, sampling settings, token budget, renderer, and test harness. Three.js evaluation measures document completion, JavaScript parse validity, browser execution, visible output, prompt adherence, and five-axis visual quality. Paired visual preference is judged in both A/B positions against a rubric generated from the task before model outputs. Position disagreement and low-confidence judgments remain unknown. Interaction coverage is limited to recorded browser actions and camera views.

JavaScript retention uses a separately pinned general coding panel with canonical-solution controls. Its isolated V8 harness and prompt protocol are disclosed in the benchmark manifest; the reported score is not presented as an official leaderboard submission. Latency, generated tokens, throughput, and peak allocated GPU memory are measured on the recorded hardware. A currency cost is reported only when an actual compute rate was supplied.

Binary intervals use Wilson intervals; paired deltas use a bootstrap clustered by task, with seeds averaged within each task. Quality averages state their valid matched-render denominator separately from overall generation and rendering coverage. Small panels and correlated prompts limit precision. Source overlap checks do not establish absence of upstream pretraining contamination.

Protocol SHA-256: {_short(benchmark.get('protocol_sha256'))}. Candidate inference artifact SHA-256: {_short(benchmark.get('candidate_inference_artifact_sha256'))}.

### Original gradient study

{_gradient_text(gradient_report)}

## Load the model

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

repo_id = {MODEL_ID!r}
revision = {revision_arg}
processor = AutoProcessor.from_pretrained(repo_id, revision=revision)
model = AutoModelForImageTextToText.from_pretrained(
    repo_id,
    revision=revision,
    dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
)
messages = [{{"role": "user", "content": [{{"type": "text", "text":
    "Create a complete HTML document with a Three.js scene: a red cube on a gray floor."}}]}}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt", enable_thinking=True,
).to(model.device)
with torch.inference_mode():
    generated = model.generate(**inputs, max_new_tokens=8192)
print(processor.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Use the exact dependency versions saved with the training and benchmark records. The example uses a smaller illustrative generation budget; benchmark settings are defined by the frozen protocol. The tokenizer, chat template, processor, and full weight files belong to the same revision. PEFT is not required to load this artifact.

## Limitations and responsible use

Generated scenes may fail to parse, depend on unavailable assets, render blank content, or satisfy only part of a prompt. Visual scoring uses model judgments and a finite camera panel; it is not a geometric proof or an exhaustive interaction test. Source data are synthetic, and quality filtering can favor the grader's preferences. Human evaluation remains useful for aesthetic and usability questions.

General coding retention is measured only on the disclosed panel. This model has not been established as safe for unreviewed execution, production autonomy, or uses outside the evaluated task. Private repository visibility is preserved by the publishing workflow.

## Reproducibility and artifact verification

- `full_parameter_training_receipt.json`: optimizer steps, native parameter coverage, corpus/config identities, and selected checkpoint.
- `parameter_update_evidence.json`: observed native gradient and parameter changes.
- `provenance.json`: pinned model, dataset, and benchmark ancestry.
- `benchmarks/`: frozen tasks, raw generations, renderer records, judge attempts, per-task scores, protocol, and aggregate receipts when available.

Training identity: {_short(training.get('training_identity_sha256'))}. Native checkpoint: {_short(training.get('checkpoint_sha256'))}. Parameter-update evidence: {_short(training.get('parameter_update_evidence_sha256'))}.

A completed local run, an uploaded checkpoint, and a verified Hub publication are recorded separately. The Run all controller reports completion only after the model, dataset, cards, and required benchmark artifacts have verified publication receipts.

## License and attribution

The immediate MiMo base model card declares MIT; its Qwen3.5-9B ancestor is Apache-2.0. Upstream model cards and lineage evidence are retained. Dataset: MIT, following the pinned source dataset; source license text and attribution are retained with the data release. The dataset source attributes its original scene generation to MiniMax M3.1 Flash. Subsequent curation and repair teachers are identified separately in the dataset manifest.

## Citation

```bibtex
@misc{{timelordraps_qwen35_9b_3d_agent,
  author = {{TimeLordRaps}},
  title = {{MiMo-V2.6-Distill-Qwen-9B 3D Agent: Full Parameter Three.js Fine-Tune}},
  year = {{2026}},
  url = {{https://huggingface.co/{MODEL_ID}}}
}}
```
'''
    provenance = {'schema': CARD_SCHEMA, 'artifact': {'repo_id': MODEL_ID, 'revision': model_revision,
        'kind': 'complete_full_finetune', 'training_method': 'full_parameter'},
        'base_model': {'repo_id': BASE_ID, 'revision': BASE_REVISION, 'relation': 'finetune'},
        'training_dataset': {'repo_id': DATASET_ID, 'revision': dataset_revision},
        'source_dataset': {'repo_id': SOURCE_ID, 'revision': source.get('revision', SOURCE_REVISION)},
        'training_receipt_sha256': _hash(training), 'export_receipt_sha256': _hash(export),
        'benchmark_receipt_sha256': _hash(benchmark) if benchmark else None,
        'benchmark_status': benchmark.get('status', 'pending'),
        'training_identity_sha256': training['training_identity_sha256'],
        'parameter_update_evidence_sha256': training['parameter_update_evidence_sha256'],
        'checkpoint_sha256': training['checkpoint_sha256'], 'hub_verified_badge_claimed': False}
    if publication.get('storage_backend') == 'google_drive':
        text, metadata, provenance = _drive_model_card(text, metadata, provenance, publication,
            model_revision=model_revision, revision_arg=revision_arg)
    return _frontmatter(metadata) + text, metadata, provenance


def _gradient_text(report):
    if not report:
        return 'The original gradient-study protocol is retained as a separate experiment. Its completion and results are pending in this release snapshot; the task benchmark does not substitute for that study.'
    return ('The original gradient study remains separately identified. Recorded state: **' +
            _cell(report.get('status', 'pending')) + '**. Its protocol hash is ' +
            _short(report.get('protocol_sha256', report.get('contract_hash'))) +
            '. Refer to the attached original study report for hypotheses, controls, branches, coverage, and results. '
            'No result is inferred from training completion alone.')


def build_dataset_card(manifest, configs=None, *, revision=None, prefix='', filter_receipt=None, publication=None):
    """Render canonical source_datasets lineage and actual snapshot statistics."""
    m = copy.deepcopy(manifest); source = m.get('source', {})
    if source.get('dataset_id') != SOURCE_ID or source.get('revision') != SOURCE_REVISION:
        raise ValueError('Dataset manifest must pin the exact requested upstream dataset and revision.')
    if source.get('license') != 'mit': raise ValueError('Expected verified MIT upstream dataset license.')
    if revision is not None and not COMMIT.fullmatch(str(revision)): raise ValueError('Dataset revision must be immutable.')
    metadata = {'pretty_name': 'ThreeJS 3D Scenes — Filtered and Audited', 'license': 'mit', 'language': ['en'],
        'task_categories': ['text-generation'], 'source_datasets': [SOURCE_ID],
        'tags': ['threejs', '3d', 'code', 'synthetic', 'quality-filtering', 'reproducibility']}
    if configs:
        if not isinstance(configs, list) or any(not isinstance(x, dict) or not x.get('config_name') or not x.get('data_files') for x in configs):
            raise ValueError('Dataset configs must be a list of config_name/data_files mappings with actual published paths.')
        metadata['configs'] = copy.deepcopy(configs)
    splits = m.get('splits', {}); rows = []
    for name, item in splits.items():
        if isinstance(item, dict): rows.append([name, item.get('num_examples', item.get('rows', item.get('count'))), item.get('num_bytes')])
        else: rows.append([name, item, None])
    gates = m.get('quality_gates', {}); filtering = dict(filter_receipt or {})
    ranked_filter = filtering.get('quality_comparator') == 'rank_top_k'
    if ranked_filter:
        from v6_topk import NAME as RANKED_NAME
        if (filtering.get('verified') is not True or filtering.get('quality_policy') != RANKED_NAME
                or filtering.get('top_k') != 512 or filtering.get('accepted_rows') != 512
                or filtering.get('quality_threshold') is not None
                or not SHA256.fullmatch(str(filtering.get('artifact_sha256','')))):
            raise ValueError('Ranked top512 card requires its verified exact selection receipt.')
        counts=[filtering.get(k) for k in ('input_rows','accepted_rows','rejected_rows','unknown_rows')]
        if any(type(x) is not int or x < 0 for x in counts) or sum(counts[1:]) != counts[0]:
            raise ValueError('Ranked selection accounting does not reconcile.')
        gate_rows=[['Selection', '512 highest saved weighted scores among valid executed eligible training rows'],
            ['Absolute quality threshold','None; this is not a strict >90 dataset'],
            ['Observed rank-512 score',filtering.get('cutoff_quality_100')],
            ['Additional disjoint study controls',64],['Selection evidence SHA-256',filtering['artifact_sha256']]]
        filter_status='This is a user-authorized **top-512 ranked selection**, not a dataset in which every row passed >90. Original scores and prior decisions are preserved. No new judgments were generated for selection.'
    elif filtering:
        if filtering.get('verified') is not True: raise ValueError('An asserted V6 filter requires a verified filter receipt.')
        if filtering.get('quality_comparator') != '>' or filtering.get('quality_threshold') != 90:
            raise ValueError('The requested filter uses strictly greater than 90, not greater than or equal to 90.')
        if (filtering.get('quality_metric') != 'task_importance_weighted_mean' or
                filtering.get('importance_method') != 'preregistered_deterministic_task_requirement_heuristic' or
                filtering.get('quality_policy') != 'strict_gt_90_task_importance_weighted_mean'):
            raise ValueError('V6 filtering must identify the actual strict task-importance weighted quality rule.')
        if not SHA256.fullmatch(str(filtering.get('artifact_sha256', ''))):
            raise ValueError('Strict quality filtering requires its actual evidence SHA-256.')
        counts=[filtering.get(key, 0 if key == 'unknown_rows' else None)
                for key in ('input_rows','accepted_rows','rejected_rows','unknown_rows')]
        if any(type(x) is not int or x < 0 for x in counts) or sum(counts[1:]) != counts[0]:
            raise ValueError('Filter row accounting does not reconcile.')
        gate_rows = [['Final quality acceptance', 'Task-importance weighted mean > 90 / 100'],
            ['Quality policy', filtering['quality_policy']], ['Filter input rows', filtering.get('input_rows')],
            ['Filter accepted rows', filtering.get('accepted_rows')], ['Filter rejected rows', filtering.get('rejected_rows')],
            ['Filter unknown rows', filtering.get('unknown_rows', 0)],
            ['Filter evidence SHA-256', filtering.get('artifact_sha256')]]
        filter_status = ('This snapshot includes a verified strict task-importance weighted quality filter: accepted training rows score '
            '**greater than 90/100**. An exact score of 90 is rejected before rounding; unknown observations remain unknown.')
    else:
        gate_rows = [[key.replace('_', ' '), value] for key, value in gates.items()]
        filter_status = 'This snapshot reports its recorded quality gates below. A strict >90/100 release filter has not been independently verified in this card snapshot.'
    for key in ('minimum_data_adherence', 'minimum_judge_confidence', 'repair_minimum_improvement'):
        if filtering and key in gates: gate_rows.append([key.replace('_', ' '), gates[key]])
    judge = m.get('judge', {})
    gallery = []
    for number, example in enumerate(m.get('gallery', [])[:4], 1):
        path = str(example.get('path', ''))
        if not path or '..' in path.split('/') or path.startswith('/') or ')' in path:
            raise ValueError('Dataset gallery paths must refer to actual repository-relative evidence.')
        prompt = ' '.join(str(example.get('prompt', '')).split())
        excerpt = prompt[:300] + ('…' if len(prompt) > 300 else '')
        gallery.append('### Executed example ' + str(number) + '\n\n' +
            'Prompt excerpt: ' + excerpt + '\n\n' +
            '![Verified executed scene ' + str(number) + '](' + path + ')\n\n' +
            'Task-importance weighted admission score: **' + _cell(example.get('weighted_quality_100')) + '/100**. '
            'This is curation evidence for the training target, not a generated-model benchmark result.')
    gallery_text = '## Verified target examples\n\n' + '\n\n'.join(gallery) if gallery else ''
    weighting_text = ('''### Task-importance weighted admission

The admission score is `10 × sum(axis_score_0_to_10 × task_importance_points) / sum(task_importance_points)`. Importance comes from a deterministic, bounded requirement heuristic using only the original prompt and explicit expected objects. The base points are prompt adherence 4, geometry 2, spatial coherence 2, materials/lighting 1, and composition 1; recorded task cues add bounded points. These are implementation-selected heuristic coefficients, not user-selected coefficients or judge-estimated importance. Complexity labels, targets, images, scores, and previous admissions cannot affect them.

The exact estimator, matched cues, per-task points, and policy hash are published with the audit. Its verified registration precedes V6 replay and admission; it does not precede the historical V5 judgments that are reused. The original unweighted `score.quality_100` remains preserved separately from the weighted `decision.quality_100` used for admission. Historical admissions under the earlier lower-threshold policy are historical counts only, never this release's accepted count.

Admission also requires prompt adherence at least 7/10, confidence at least 0.6, no severe defects, and verified execution of the exact target HTML. All eligible official-training representatives receive an accounted-for outcome; there is no accepted-count cap. Poor or missing publisher previews cannot silently remove a representative from executed-reference assessment. Original development and test assignments stay unchanged.
''' if filtering else '')
    if filtering and m.get('judge', {}).get('grading_policy'):
        weighting_text = weighting_text.replace(
            'Its verified registration precedes V6 replay and admission; it does not precede the historical V5 judgments that are reused. The original unweighted `score.quality_100` remains preserved separately from the weighted `decision.quality_100` used for admission.',
            'The strict task-importance admission policy is registered before replay. Exact source-matched historical axis observations are reaggregated under that policy; their former decisions are preserved as history and are not relabeled. Missing or unknown historical evidence receives fresh source-covered grading. Both active `score.quality_100` and `decision.quality_100` use task weights; the unweighted value is separately recorded.')
        weighting_text += ('\nFor missing or unknown historical evidence, the complete source text and expected objects form a deterministic rubric, graded in pages of at most six source spans. '
            'The initial allowance is 4,096 output tokens and 300 seconds; one retry allows 8,192 tokens and 600 seconds. '
            'A normal end-of-sequence marker and complete page coverage are required. Missing visible requirements cap adherence. '
            'Source-character coverage does not prove atomic semantic completeness. Temporal and interactive requirements remain unobservable from static images. '
            'Pairwise preferences compare visible source-span fulfillment in both presentation orders.\n')
    if ranked_filter:
        weighting_text = '''### Ranked admission from completed saved judgments

The regular full-parameter training corpus is exactly the highest-ranked 512 eligible original-training representatives with valid saved weighted scores and verified executions. Ranking is descending by the unrounded saved weighted score, then ascending original task ID for deterministic ties. No absolute score cutoff is applied. Historical adherence, confidence and defect flags remain visible; rank admission does not assert that those prior quality gates passed.

Existing judgment versions are retained, not rerun or retrospectively normalized. Cross-version score calibration and human assessment of the ranking are not established. The immutable grading-parent commit, complete ranking, exclusions, boundary score, selected raw evidence, and selection policy are in the replay archive. A separate scientific child identity records this changed selection rule. Development and test remain held out. The next64 rankable examples are separate gradient-study controls and do not enter the512-example regular SFT corpus. The study uses500 candidates from the top512 and those64 external controls. Original >90 decisions remain historical evidence, not relabeled passes.
'''
    text = f'''# ThreeJS 3D Scenes — Filtered and Audited

A traceable derivative of [{SOURCE_ID}](https://huggingface.co/datasets/{SOURCE_ID}) for training and evaluating natural-language-to-Three.js models. It preserves the original task identity and distinguishes source scenes, screening decisions, bounded repairs, executed visual evidence, and actual training exposure.

**Snapshot status:** {_cell(m.get('experiment_status', m.get('snapshot_semantics', 'Status not recorded')))}. {filter_status}

## Dataset lineage

{_table(['Role', 'Repository', 'Immutable revision'], [
    ['Source', SOURCE_ID, SOURCE_REVISION], ['Filtered derivative', DATASET_ID, revision],
    ['Associated downstream model', MODEL_ID, None]])}

The YAML header contains `source_datasets: [ccore/ThreeJS-3D-Scenes]`, the canonical Hugging Face source-dataset field. The exact source revision, filtering configuration, code hashes, and evidence digests are recorded in `provenance.json` and the release manifest. Original scene generation is attributed by the source to MiniMax M3.1 Flash; later repair and curation steps have their own provenance.

## Contents and configurations

{_table(['Configuration', 'Purpose'], [
    ['sft', 'Accepted train records and fixed held-out development/test records, including original task identity and reasoning-plus-code target.'],
    ['audit', 'One decision record per source row, including rejection or acceptance reason, score provenance, repair status, and exposure evidence.'],
    ['visual_evidence', 'Renderer and grader observations with frame paths, hashes, statuses, and failure categories.']])}

The configuration paths in the YAML header are the authoritative loader mapping for this snapshot. JSON replay files preserve the exact prompts, completions, split membership, and source-code/configuration identities needed to reconstruct the experiment. A published dataset does not include model or optimizer tensors.

## Source and split statistics

Source rows recorded: **{_cell(source.get('source_rows'))}**.

{_table(['Split', 'Examples', 'Bytes if recorded'], rows) if rows else 'Split statistics have not been recorded in this snapshot.'}

{_table(['Audit category', 'Recorded count'], [[key.replace('_', ' '), value] for key, value in m.get('audit_counts', {}).items()]) if m.get('audit_counts') else 'Audit counts are pending.'}

The original split and source row IDs are retained. Train, development, and test are checked for source identity and normalized prompt overlap. Development records support loss-based checkpoint selection. Test tasks are frozen before evaluation and cannot enter training, repair selection, or checkpoint selection. Benchmark stratification and any excluded near-duplicate components are recorded in the benchmark protocol.

{gallery_text}

## Construction and quality controls

{_table(['Recorded gate', 'Value'], gate_rows) if gate_rows else 'Quality gate evidence is pending.'}

{weighting_text}

1. Pin the source revision and retain original source identity and content hashes.
2. Screen publisher previews, keeping preview judgments separate from executed-render judgments.
3. Execute candidate scenes in the pinned Three.js renderer and record errors, captures, and dependency checks.
4. Apply the configured independent visual grading and bounded repair policy, preserving both original and repaired content and each decision.
5. Apply the release's verified acceptance rule; freeze split membership and record every accepted/rejected source row.
6. Record optimizer exposure separately so acceptance into the corpus is not confused with actual use in a selected checkpoint.

The grader is {_short(judge.get('model_id'))}, revision {_short(judge.get('revision'))}, precision {_short(judge.get('precision'))}. It can also act as the explicitly bounded repair teacher when the manifest records that role. A model judgment is a measured rubric assessment, not ground truth. Invalid or missing judgments remain unknown and are not imputed as zero.

## Record semantics

Use the dataset's actual feature schema from its published data files. Task ID, original source split/row, task text, expected objects, complexity level, and original/repaired target fields remain distinct. Score records identify whether their evidence was a publisher preview or a document executed in the controlled renderer. Training exposure distinguishes attempted batches, successful optimizer steps, and the prefix represented by the selected checkpoint when those observations are available; absent exposure remains unknown. Data accepted after a selected checkpoint need not have been used to train it.

The release replay bundle includes verified input-file digests, code hashes, configuration, dependency versions, and evidence inventory. Incomplete or unverified local files are omitted explicitly. The training-cache repository is not required to interpret a complete dataset release.

## Load a pinned snapshot

```python
from datasets import load_dataset

repo_id = {DATASET_ID!r}
revision = {repr(revision) if revision else '"<immutable dataset commit from the Files and versions tab>"'}
sft = load_dataset(repo_id, "sft", revision=revision)
audit = load_dataset(repo_id, "audit", revision=revision)
```

Choose a configuration and split actually listed in this snapshot's metadata. Authentication is required when the repository is private.

## Limitations and appropriate use

This is a synthetic, source-derived corpus. Filtering can narrow the distribution and favor the visual judge's preferences. Repairs may increase consistency with the grader. Scores from previews do not certify current execution, and a finite set of browser views does not prove complete geometric, temporal, or interactive correctness. Dataset and prompt overlap checks cannot rule out contamination in upstream model pretraining.

Use held-out records for research evaluation and report their exact revision, split, prompt protocol, and metric denominator. The release does not establish performance on unrelated 3D engines, external assets, all browser versions, or every requested interaction. Generated JavaScript requires isolated execution and review.

## License, attribution, and citation

MIT. The pinned source license and CCORE attribution are retained. Derived filtering and repair metadata are provided with the same license, subject to any upstream content obligations documented by the source.

```bibtex
@misc{{timelordraps_threejs_filtered,
  author = {{TimeLordRaps}},
  title = {{ThreeJS 3D Scenes: Filtered and Audited}},
  year = {{2026}},
  url = {{https://huggingface.co/datasets/{DATASET_ID}}},
  note = {{Derived from ccore/ThreeJS-3D-Scenes}}
}}
```
'''
    provenance = {'schema': CARD_SCHEMA, 'artifact': {'repo_id': DATASET_ID, 'revision': revision, 'kind': 'derived_dataset'},
        'source_datasets': [{'repo_id': SOURCE_ID, 'revision': SOURCE_REVISION, 'relation': 'filtered_and_audited'}],
        'source_manifest_sha256': _hash(m), 'filter_receipt_sha256': _hash(filtering) if filtering else None,
        'source_hashes': m.get('source_hashes'), 'judge': judge, 'license': 'mit',
        'quality_policy': filtering.get('quality_policy'), 'quality_metric': filtering.get('quality_metric'),
        'curation_identity_sha256': filtering.get('curation_identity_sha256'),
        'training_exposure': m.get('training_exposure'), 'unknowns_imputed_as_zero': False}
    if (publication or {}).get('storage_backend') == 'google_drive':
        text, metadata, provenance = _drive_dataset_card(text, metadata, provenance, dict(publication), revision)
    return _frontmatter(metadata) + text, metadata, provenance


def _drive_card_identity(publication, revision):
    from v6_drive_release import REVISION_KIND
    if publication.get('revision_kind') != REVISION_KIND:
        raise ValueError('Drive release cards require the explicit manifest revision namespace.')
    folder_id = publication.get('drive_folder_id')
    if not isinstance(folder_id, str) or re.fullmatch(r'[A-Za-z0-9_-]+', folder_id) is None:
        raise ValueError('Drive release card needs its actual managed folder ID.')
    if revision is not None and SHA256.fullmatch(str(revision)) is None:
        raise ValueError('A Drive card revision must be its full manifest SHA256.')
    url = 'https://drive.google.com/drive/folders/' + folder_id
    if publication.get('drive_folder_url') != url:
        raise ValueError('Drive card URL and folder identity differ.')
    return {'storage_backend': 'google_drive', 'revision_kind': REVISION_KIND,
        'drive_folder_id': folder_id, 'drive_folder_url': url,
        'drive_manifest_sha256': revision, 'hf_release_mutated': False}


def _drive_model_card(text, metadata, provenance, publication, *, model_revision, revision_arg):
    """Change destination/loading claims only; preserve measured science text."""
    identity = _drive_card_identity(publication, model_revision)
    dataset_url = publication.get('dataset_drive_folder_url')
    if not isinstance(dataset_url, str) or re.fullmatch(r'https://drive\.google\.com/drive/folders/[A-Za-z0-9_-]+', dataset_url) is None:
        raise ValueError('Drive model card needs the verified training-dataset Drive folder.')
    text = text.replace('https://huggingface.co/datasets/' + DATASET_ID, dataset_url)
    text = text.replace('https://huggingface.co/' + MODEL_ID, identity['drive_folder_url'])
    text = text.replace('The repository contains standalone native Transformers weights',
        'The Drive release contains standalone native Transformers weights')
    text = text.replace('Hugging Face lineage is encoded in the YAML header with `base_model` and `base_model_relation: finetune`. '
        'The training dataset links its own upstream source through `source_datasets`. Immutable revisions, transformation evidence, and exact file digests are also recorded in `provenance.json`.',
        'The base-model lineage remains in `base_model` and `base_model_relation: finetune`. The derived dataset and trained model are published on Google Drive. '
        'Logical artifact names retain their historical identifiers; they do not assert a Hugging Face upload. '
        'Each Drive release revision is the SHA-256 of a verified immutable manifest containing exact file identities. '
        'Source Hugging Face revisions remain separately pinned in `provenance.json`.')
    text = text.replace('Publishing measured results and this completed card can create a later repository commit with the same byte-identical inference files;',
        'Publishing measured results and this completed card can create a later Drive manifest with the same byte-identical inference files;')
    text = text.replace('Private repository visibility is preserved by the publishing workflow.',
        'The managed Drive release remains private; this workflow does not change sharing permissions.')
    text = text.replace('A completed local run, an uploaded checkpoint, and a verified Hub publication are recorded separately.',
        'A completed local run, a stored checkpoint, and a verified Drive release are recorded separately.')
    old = 'repo_id = ' + repr(MODEL_ID) + '\nrevision = ' + revision_arg
    if text.count(old) != 1:
        raise ValueError('Drive model loading example could not be bound unambiguously.')
    text = text.replace(old, '# Restore the exact file names and SHA256 values from the Drive release manifest.\n'
        'model_dir = "/content/verified_drive_model"')
    text = text.replace('AutoProcessor.from_pretrained(repo_id, revision=revision)',
        'AutoProcessor.from_pretrained(model_dir, local_files_only=True)')
    text = text.replace('    repo_id,\n    revision=revision,\n', '    model_dir,\n    local_files_only=True,\n')
    metadata = copy.deepcopy(metadata); metadata.pop('datasets', None)
    metadata.update(storage_backend='google_drive', release_revision_kind=identity['revision_kind'])
    metadata['tags'].append('google-drive-release')
    provenance = copy.deepcopy(provenance)
    provenance['artifact'].update(identity, logical_artifact_id=MODEL_ID)
    provenance['training_dataset'].update(storage_backend='google_drive',
        revision_kind=identity['revision_kind'], drive_folder_url=dataset_url)
    return text, metadata, provenance


def _drive_dataset_card(text, metadata, provenance, publication, revision):
    identity = _drive_card_identity(publication, revision)
    text = text.replace('https://huggingface.co/datasets/' + DATASET_ID, identity['drive_folder_url'])
    text = text.replace('The YAML header contains `source_datasets: [ccore/ThreeJS-3D-Scenes]`, the canonical Hugging Face source-dataset field.',
        'The YAML header retains `source_datasets: [ccore/ThreeJS-3D-Scenes]` for upstream lineage. '
        'This derived snapshot is stored on Google Drive. Its revision is a verified manifest SHA-256; '
        'the historical logical artifact name does not claim publication to Hugging Face.')
    begin = text.index('## Load a pinned snapshot\n')
    end = text.index('## Limitations and appropriate use\n', begin)
    replacement = '''## Load a pinned Drive snapshot

Restore the files named by this immutable Drive release manifest, preserving their logical relative paths and checking their SHA-256 values. The workflow publishes the dataset card, manifest, configurations, and replay evidence together. Read access to the private Google account is required.

```python
import json
from pathlib import Path
from datasets import load_dataset

root = Path("/content/verified_drive_dataset")
manifest = json.loads((root / "dataset_manifest.json").read_text())
configs = {item["config_name"]: item for item in manifest["configs"]}
def load_config(name):
    data_files = {
        item["split"]: [str(root / path) for path in item["path"]]
        for item in configs[name]["data_files"]
    }
    return load_dataset("json", data_files=data_files)
sft = load_config("sft")
audit = load_config("audit")
```

'''
    text = text[:begin] + replacement + text[end:]
    metadata = copy.deepcopy(metadata)
    metadata.update(storage_backend='google_drive', release_revision_kind=identity['revision_kind'])
    metadata['tags'].append('google-drive-release')
    provenance = copy.deepcopy(provenance)
    provenance['artifact'].update(identity, logical_artifact_id=DATASET_ID)
    return text, metadata, provenance


def prepare_model_card(folder, config, training, export, dataset_manifest, benchmark=None, **kwargs):
    markdown, metadata, provenance = build_model_card(config, training, export, dataset_manifest, benchmark, **kwargs)
    return _prepare(folder, markdown, metadata, provenance, 'model')


def prepare_dataset_card(folder, manifest, configs=None, **kwargs):
    markdown, metadata, provenance = build_dataset_card(manifest, configs, **kwargs)
    return _prepare(folder, markdown, metadata, provenance, 'dataset')


def _prepare(folder, markdown, metadata, provenance, kind):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    paths = [_write(folder / 'README.md', markdown), _write(folder / 'provenance.json', provenance)]
    receipt = {'schema': CARD_SCHEMA, 'kind': kind, 'prepared': True, 'remote_verified': False,
        'metadata': metadata, 'files': {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths},
        'provenance_sha256': _hash(provenance)}
    paths.append(_write(folder / 'card_receipt.json', receipt))
    return {'files': paths, 'receipt': receipt, 'markdown': markdown, 'metadata': metadata}

# times-colab-helpers

**Train models. Judge datasets. Rank examples. Run measured improvement experiments.**

`times-colab-helpers` provides reusable Python building blocks for supervised
training, LM-as-a-judge evaluation, dataset selection, reinforcement learning,
and bounded recursive improvement workflows. Use your own models, datasets,
rubrics, verifiers and storage locations. The same helpers work in Colab and
ordinary Python environments.

Python 3.11+ is required. The base package uses only the standard library.
Importing it does not authenticate, download, install, mount storage, execute a
model, train, or publish anything.

## Install

Install a built wheel, or install from a source checkout:

```bash
python -m pip install ./times_colab_helpers-0.3.0-py3-none-any.whl
# Development checkout:
python -m pip install -e '.[dev]'
```

Choose optional dependencies for the work you intend to run:

```bash
python -m pip install 'times-colab-helpers[training]' # Supervised causal-LM training
python -m pip install 'times-colab-helpers[rl,lora]'  # GRPO and optional LoRA
python -m pip install 'times-colab-helpers[mcp]'      # HTML generation as an MCP tool
```

The named installation commands require a published release. Before the first
publication, install the matching local wheel with extras, or use `-e '.[rl,lora]'`
inside the source checkout. Model and GPU compatibility depend on your chosen
backend, model and environment.

## Judge and rank a dataset

```python
from times_colab_helpers import (
    ChatClient,
    Criterion,
    Rubric,
    LMJudge,
    DatasetJudge,
    read_jsonl,
    top_k,
)

client = ChatClient(
    endpoint="http://localhost:8080/v1/chat/completions",
    model="your-served-judge",
    revision="your-deployment-version",
    generation={"temperature": 0},
)
rubric = Rubric(
    criteria=(
        Criterion("correctness", "Is the response correct?", maximum=5, weight=3),
        Criterion("coverage", "Does it include every requested item?", maximum=5),
    ),
    revision="rubric-1",
)
rows = read_jsonl("dataset.jsonl")
observations = DatasetJudge(LMJudge(client, rubric), workers=8).run(
    rows,
    output_path="./experiment/judgments.jsonl",
)
best = top_k(observations, 512, minimum_score=0.8)
```

The model endpoint and revision are explicit. Use `FunctionClient` to wrap a
local model or another provider. Workers are configurable; the library does
not impose a generation-token cap. Resume identity includes input content,
rubric and model configuration. Unknown/error judgments remain unscored and
cannot enter top-k selections. Pairwise comparisons check both candidate orders.

## Train on selected data

```python
from times_colab_helpers import TrainingConfig, SFTTraining

selected_ids = {item.record_id for item in best}
training_rows = [row for row in rows if str(row["id"]) in selected_ids]
config = TrainingConfig(
    model="organization/your-base-model",
    output_dir="./experiment/training",
    text_column="text",
    batch_size=2,
    gradient_accumulation_steps=4,
    max_steps=100,
)
result = SFTTraining(config).run(training_rows)
```

Each selected row must contain the configured training text column. Separate
held-out data before selection and training. `split_dataset` provides stable
ID-based splitting; domain-specific semantic deduplication remains your choice.
Training supports explicit model revisions, local model/tokenizer objects,
checkpoint resume, callbacks and optional LoRA. It does not push models to a Hub
or enable hosted experiment tracking automatically.

## Reinforcement learning and RSI

`GRPOTraining` connects your selected model and prompt dataset to TRL with your
reward functions. `verifier_reward`, `WeightedReward` and `LengthPenalty` compose
format checks, task verifiers, judged quality, and configurable length costs.
Unknown verification does not silently become a valid reward.

`RSIExperiment` coordinates explicit **generate → judge → select → train → evaluate**
callbacks. It uses a separate held-out evaluation, records each attempt, and
promotes a candidate only when the configured gates and measured improvement
pass. Iteration/time/reported-cost limits are explicit. The library coordinates
recursive improvement experiments; improvement remains an empirical result.

## Other building blocks

| Task | Interface |
| --- | --- |
| Compare models using the same judge and input set | `Benchmark` |
| Run resumable notebook steps with artifact validation | `ColabWorkflow` / `Workflow` |
| Store verified recovery checkpoints with retention | `DriveCheckpointStore` |
| Create and repair isolated Python environments | `Environment` |
| Run processes with progress, cancellation and secret redaction | `run_command` |
| Verify files and materialize caller-supplied source profiles | `Profile`, `artifacts` |
| Run externally supplied scientific workflow drivers | `ScientificWorkflow` |
| Generate verified HTML through any model client | `SceneAgent` |
| Expose successful HTML as an MCP text result | `MCPServer` |
| Convert, quantize and prepare a llama.cpp server command | `GGUFModel` |
| Put intervals on rates and differences | `wilson_interval`, `bootstrap_interval` |
| Check a judge against human or reference labels | `agreement_report`, `require_agreement` |
| Wait for a free GPU and cap hours across sessions | `wait_for_gpu`, `TimeBudget` |
| Copy large files off a mount that fails partway | `resumable_copy` |
| Upload privately, verify hashes, audit visibility | `upload_private`, `visibility_report` |

Full checkpoints can stay in a local directory or mounted Google Drive. The
checkpoint store copies, hashes and reads back a complete checkpoint before
updating its latest pointer or applying retention. It does not enumerate or
delete unrelated account storage.

For VM-loss recovery with no remote rename or pruning, use the opt-in
[durable training journal and mirror](docs/durable-checkpoints.md).

## Documentation and examples

- [Judging, rankings and pairwise evaluation](docs/judging.md)
- [Supervised training](docs/training.md)
- [RL and bounded RSI](docs/rl-rsi.md)
- [Model comparisons](docs/benchmarks.md)
- [Intervals, judge checks, GPU sharing and private uploads](docs/evaluation-and-sessions.md)
- [Workflow, storage and integrations](docs/workflows.md)
- [Offline quickstart](examples/offline_quickstart.py)
- [Testing and contribution](CONTRIBUTING.md)

## Privacy and reproducibility

This source tree contains no bundled owner profiles, account destinations,
model weights, private datasets or historical experiment records. Runtime
credentials come from your environment or secret provider. Output directories
belong to your experiment; judgment reasons and generated text can contain
dataset content, so treat those outputs according to your data's access rules.

`scripts/check_public.py` checks the exact source and distribution contents.
An optional private denylist can remain outside the project. The scan is a
bounded publication check, not a proof that arbitrary secrets cannot exist.

Tests distinguish synthetic model fixtures, real local HTTP and filesystem
execution, optional tiny CPU training, and live GPU/model experiments. A passing
software test does not establish model quality or judge reliability.

## License

MIT. Model weights, datasets and optional third-party backends retain their own
licenses and access requirements.

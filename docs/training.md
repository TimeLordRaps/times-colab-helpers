# Train a caller-selected language model

`SFTTraining` provides explicit supervised causal-language-model training through
Transformers `Trainer`. The model, dataset and output directory are required
inputs. Other model types can use the trainer-factory extension point. Importing
the library does not load a model, authenticate, or install training packages.

Install the optional `training` dependencies in the environment where training
will actually run. The base helpers remain usable without Torch or Transformers.

## Supervised training

```python
from times_colab_helpers import SFTTraining, TrainingConfig

config = TrainingConfig(
    model="YOUR_MODEL_ID_OR_LOCAL_DIRECTORY",
    output_dir="./runs/supervised",
    model_revision="YOUR_PINNED_REVISION",  # Omit for a verified local model.
    text_column="text",
    max_length=4096,
    batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    max_steps=200,
    save_steps=50,
)

rows = [
    {"text": "Question: What is two plus two? Answer: Four."},
    {"text": "Question: Name a primary color. Answer: Blue."},
]
result = SFTTraining(config).run(rows)
print(result.status, result.model_dir)
```

This example selects ordinary full-parameter training. Set `use_cpu=True` for
an appropriately small CPU workload. Select `bf16` or `fp16` only when the chosen
hardware/backend supports it. Batch size, gradient accumulation, optimizer,
gradient checkpointing and sequence length are configurable; this library does
not certify a batch size against an unknown GPU.

Plain text is tokenized with truncation at `max_length`; every unmasked token is
a training target. For assistant-only or other selective losses, supply
pretokenized rows containing aligned `input_ids` and `labels`, using `-100` for
ignored targets. Apply the chosen tokenizer's chat template before tokenization
when preparing conversations. Padding is masked separately, so a genuine EOS
token remains a target even if the tokenizer uses EOS as its padding token.

Hugging Face `Dataset` objects are accepted. For custom dataset objects, supply
a stable `dataset_id` covering the exact data and preprocessing revision. JSON
rows are hashed directly; backend Dataset fingerprints are also supported.
Receipts contain the resulting configuration/data identity, not raw examples.

## Optional LoRA

```python
from times_colab_helpers import LoRAConfig, SFTTraining, TrainingConfig

config = TrainingConfig(
    model="YOUR_MODEL_ID_OR_LOCAL_DIRECTORY",
    output_dir="./runs/lora",
    lora=LoRAConfig(target_modules=("q_proj", "v_proj"), rank=16, alpha=32),
    max_steps=200,
)
result = SFTTraining(config).run(rows)
```

Install the optional `lora` dependencies. Target-module names depend on the
chosen architecture; the example names are not universal. LoRA artifacts remain
adapters and require their matching base model. The helper does not silently
merge adapters or publish model weights.

## Checkpoints and explicit recovery

The backend saves ordinary Trainer checkpoints according to `save_steps`.
To persist those complete checkpoints to a mounted filesystem, pass an owned
checkpoint store:

```python
from times_colab_helpers import DriveCheckpointStore

store = DriveCheckpointStore(
    "/content/drive/MyDrive/my-training-checkpoints",
    run_id="supervised-run-001",
    keep=2,
)
result = SFTTraining(config).run(rows, checkpoint_store=store)
```

Mount Drive explicitly beforehand when running in Colab. The default backend's
save callback copies a checkpoint only after Trainer announces its save; it
verifies the mounted filesystem copy before retention. This is not independent
Google Drive service durability or quota verification.

Resume by naming the actual saved Trainer checkpoint:

```python
result = SFTTraining(config).run(
    rows,
    resume_from_checkpoint="./runs/lora/checkpoint-100",
)
```

An existing helper-managed output directory must have the same configuration
and data identity, and requires an explicit resume checkpoint. An unrelated
nonempty directory is rejected. Output-path changes do not change the training
identity, allowing a copied checkpoint to resume in a fresh runtime. The caller
is responsible for verifying an externally supplied checkpoint's provenance.

`final-model/` is an inference/export artifact. It is not described as a complete
optimizer recovery checkpoint. Training receipts distinguish completion from
failure/cancellation, and a nonfinite metric fails validation.

## Custom backends

`SFTTraining(config, trainer_factory=factory)` calls `factory(TrainingRequest)`.
The request contains the selected configuration, datasets, optional already
loaded model/tokenizer, callbacks and checkpoint store. The returned object
implements `train(resume_from_checkpoint=...)`, `save_model(path)`, `save_state()`
and `state.global_step`. Custom factories own backend-specific preparation and
checkpoint integration; the result records `backend="custom"`.

Credentials belong in the runtime's secret provider or authentication environment.
Credential-bearing configuration keys are rejected. External experiment tracking
and Hub publication are disabled by this adapter; publication is a separate
explicit operation.

## Evidence and upstream APIs

Default tests exercise synthetic trainer contracts and lifecycle behavior.
Opt-in CPU integration tests execute two real optimization steps with a tiny
randomly initialized local model and a local tokenizer; they never download
pretrained weights. These tests establish execution, not useful model quality.

- [Transformers Trainer](https://huggingface.co/docs/transformers/main_classes/trainer)
- [PEFT model configuration](https://huggingface.co/docs/peft/guides/peft_model_config)

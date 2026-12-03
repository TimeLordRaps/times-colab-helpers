# Verified rewards, reinforcement learning and bounded improvement loops

The helpers separate reward measurement, policy training and experiment
orchestration. A failed judge call is not a measured zero, and completing an
iteration is not evidence that a model improved.

## Rewards

`verifier_reward` converts a hard verifier's Boolean result into a measured
reward: true is 1, false is 0. `None` remains unknown; an exception remains an
error. Exceptions are represented by type in persisted reward summaries, not
their potentially private response text.

`WeightedReward` applies hard checks before spending calls on rubric scores:

```python
from times_colab_helpers import LengthPenalty, WeightedReward

reward = WeightedReward(
    scores={
        "correctness": lambda response, context: context["correctness_score"],
        "coverage": lambda response, context: context["coverage_score"],
    },
    weights={"correctness": 3, "coverage": 1},
    verifiers={"format": lambda response, context: response.startswith("<html")},
    length_penalty=LengthPenalty(threshold=16384, coefficient=0.1, exponent=2),
)

observed = reward.evaluate(
    "<html>synthetic example</html>",
    {"correctness_score": 0.8, "coverage_score": 1.0, "token_count": 300},
)
score = observed.require_score()
```

The format check above is an illustrative predicate, not an HTML verifier. Use
a parser, compiler, test suite, renderer or domain verifier appropriate to the
actual task. Rubric scores must be finite values in [0, 1]. Hard rejection yields
verified zero; missing/error observations remain untrainable. Zero-weight score
functions are not called.

The optional length penalty is zero through the configured token threshold,
then increasingly negative. `token_count` must come from the selected tokenizer.
There is no positive incentive to expose hidden reasoning and no assumption
that a character count is a token count.

## GRPO training

Install the `rl` extra. Choose a policy, prompt dataset, reward implementation,
generation limits and output location explicitly:

```python
from times_colab_helpers import GRPOTraining, RLConfig, RewardResult


def reward_batch(completions, **dataset_columns):
    # Replace with the actual domain verifier and/or configured judge.
    return [RewardResult("verified", float(bool(text.strip()))) for text in completions]


config = RLConfig(
    model="YOUR_POLICY_ID_OR_LOCAL_DIRECTORY",
    output_dir="./runs/rl",
    reward_revision="YOUR_VERIFIER_AND_JUDGE_REVISION",
    batch_size=2,
    gradient_accumulation_steps=4,
    num_generations=8,
    max_completion_length=16384,
    max_steps=100,
    save_steps=25,
)
result = GRPOTraining(config, [reward_batch]).run(
    [{"prompt": "Produce a valid response for this synthetic task."}],
)
```

The included reward is a wiring example, not a useful quality objective. TRL
accepts text prompts or conversational prompts in a `prompt` column and forwards
other dataset columns to reward functions. Reward callbacks must return one
finite verified score per completion. Unknown or failed rewards stop the update
instead of being silently converted to negative feedback. Reward revision is
part of the resume identity and must change with verifier/judge behavior.

Parallel generation count and training batches are configurable. Their global
batch divisibility constraints are validated by TRL against the actual runtime.
There is no hidden 8,192-token cap: `max_completion_length` is an explicit setting.
Additional supported GRPO options can be supplied through `trainer_options`,
including vLLM settings when the caller has configured that backend. Explicit
fields and publication/logging defaults cannot be overridden through that map.

LoRA, saved-checkpoint persistence, explicit resume and already-loaded
model/tokenizer arguments follow the supervised-training API. See
[training](training.md). The adapter disables completion logging and automatic
Hub publication. A caller who needs different trainer behavior can provide an
explicit custom trainer factory.

## RSI orchestration

`RSIExperiment` coordinates the following caller-supplied operations:

1. Generate candidate training examples from the current incumbent.
2. Judge those examples using the configured evidence and rubric.
3. Select training rows according to an explicit policy.
4. Train a separate candidate artifact.
5. Evaluate the candidate on held-out data and apply the promotion gate.

```python
from times_colab_helpers import RSIConfig, RSIExperiment

experiment = RSIExperiment(
    RSIConfig(
        output_dir="./runs/improvement",
        policy_revision="YOUR_CALLBACK_AND_DATA_POLICY_REVISION",
        max_iterations=3,
        min_improvement=0.01,
        max_total_cost=10.0,
        max_seconds=3600,
    ),
    generate=generate_examples,
    judge=judge_examples,
    select=select_training_rows,
    train=train_separate_candidate,
    evaluate=evaluate_on_held_out,
)
result = experiment.run("YOUR_INITIAL_MODEL_REFERENCE", held_out_rows)
```

Callback signatures are:

| Callback | Arguments | Return value |
| --- | --- | --- |
| `generate` | `IterationContext` | Generated examples |
| `judge` | Examples, context | Judgment records |
| `select` | Judgment records, context | Selected training data |
| `train` | Selected data, context | `Candidate(model_reference, cost=...)` |
| `evaluate` | Model reference, held-out rows | `Evaluation(score, passed, sample_count, metrics=..., cost=...)` |

Only the evaluation callback receives held-out rows through this API. Callbacks
remain ordinary Python and are responsible for avoiding train/evaluation leakage
through external state. Use content-pinned model/data references and a versioned
callback policy. Repeated model selection on one held-out set can overfit that
selection set; retain a separate untouched final test set for a final claim.

Promotion requires a passed gate, finite measured score, the same evaluated
sample count as the incumbent, and improvement strictly exceeding
`min_improvement`. Set `maximize=False` for losses or other lower-is-better
metrics. An unknown baseline stops before generation. Failed gates, missing
scores and regressions leave the recorded incumbent unchanged. A candidate must
use a separate artifact reference; callbacks must preserve incumbent weights.

`IterationContext` supplies the iteration number, incumbent, work directory and
remaining reported cost/time budgets. Candidate cost covers generation, judging,
selection and training; evaluation reports its additional cost. Units are
caller-defined and must be consistent. Limits are checked between callbacks and
before promotion. They are cooperative limits, not forced interruption inside a
callback or an independent billing cap. A callback must honor its own request
timeouts, cancellation and remaining budget.

The report is saved after each completed stage/iteration. Resume requires exact
configuration, callback policy, initial model and held-out identity. Completed
experiments are returned without replaying callbacks. A failed or interrupted
phase requires investigation and is never silently replayed. This prevents an
uncertain training or paid API call from being repeated by an automatic retry.

These mechanisms make experiments bounded and reviewable. They do not promise
automatic recursive self-improvement; improvement remains an observed outcome.

## Backend references and validation

- [TRL 1.8 GRPO trainer and reward API](https://huggingface.co/docs/trl/v1.8.0/en/grpo_trainer)
- [Transformers Trainer and checkpoint recovery](https://huggingface.co/docs/transformers/main_classes/trainer)

Unit tests use synthetic callback/backend contracts. Optional CPU integration
tests execute a real GRPO step with a tiny randomly initialized local policy and
a synthetic verifier reward. No pretrained model or external judge is required.

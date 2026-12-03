# Compare a base model with a trained model

Use the same records, generation prompt construction, rubric and judge for every
model. Select each endpoint and deployed revision explicitly. The benchmark does
not select or download models and adds no generation token limit.

```python
from times_colab_helpers import (
    Benchmark,
    ChatClient,
    Criterion,
    LMJudge,
    Rubric,
)

base = ChatClient(
    endpoint="http://localhost:8080/v1/chat/completions",
    model="your-base-model",
    revision="your-base-revision",
    generation={"temperature": 0},
    timeout=600,
)
trained = ChatClient(
    endpoint="http://localhost:8081/v1/chat/completions",
    model="your-trained-model",
    revision="your-trained-revision",
    generation={"temperature": 0},
    timeout=600,
)
judge_client = ChatClient(
    endpoint="http://localhost:8082/v1/chat/completions",
    model="your-judge-model",
    revision="your-frozen-judge-revision",
    generation={"temperature": 0},
    timeout=600,
)
judge = LMJudge(
    judge_client,
    Rubric(
        criteria=(
            Criterion("correctness", "Check the response against the prompt and reference.", maximum=5),
            Criterion("completeness", "Check that every requested item is addressed.", maximum=5),
        ),
        revision="comparison-rubric-1",
    ),
)

comparison = Benchmark({"base": base, "trained": trained}, judge, workers=4)
result = comparison.run(
    [
        {"id": "example-1", "prompt": "What is 2 + 2?", "reference": "4"},
        {
            "id": "example-2",
            "prompt": "Name two primary colors of light.",
            "reference": "Any two of red, green and blue.",
        },
    ],
    output_dir="./experiment/base-comparison",
)
print(result.status)
print(result.report["models"])
print(result.report["comparisons"])
print(result.report_path)
```

`FunctionClient` and custom `ModelClient` implementations work here too. Set
`api_key_env` on authenticated HTTP clients so credential values remain outside
configuration. Revisions must identify the actual model and inference settings;
the library cannot detect an operator silently changing a remote deployment.

## What is compared

The generator receives only the configured prompt column, plus the same optional
`system_prompt` for all models. It does not receive the reference answer. The
judge receives the original record fields and canonical `prompt` and `response`
fields; those two fields are replaced with the actual generation prompt and
output. Model aliases are not added to the judge record.

Use `id_key` and `prompt_key` for datasets with different column names. The ID
column must be distinct from the prompt column and from the canonical `prompt`
and `response` fields. IDs must be unique strings or integers. Prompts must be
nonempty text. Records are frozen in memory so every model sees identical input.

The same `LMJudge` and rubric are used throughout. If their identities change,
or a model client changes identity, the operation stops; construct a new
`Benchmark` to declare the changed comparison. Caller-controlled input fields
may reveal model origin, so remove those fields yourself when you need blinded
judging. A frozen judge reduces one source of variation; it does not establish
that the judge is unbiased or correct.

## Counts, means and paired deltas

Each model's report contains:

- Total records and successful generations.
- Generation/preparation failures, complete scores, unknown judgments and judgment errors.
- Mean normalized score over its complete judgments, and the scored fraction.

For every model pair, the report separately computes means and the mean
`second_model − first_model` score difference **on the exact intersection of
records with complete scores for both models**. It reports that intersection's
size, missing/unscored count and whether all requested records were comparable.
An empty intersection produces `None`, not zero. Unknown and failed observations
never become low scores or ties.

Per-model means may use different subsets when coverage differs; use the paired
fields for a matched comparison. Even a complete paired difference is a
descriptive observation, not a significance test or proof of improvement.
The library does not declare a winner automatically.

## Render each model's output before judging

For image-capable judging, an explicit preparation callback can render the
particular response being evaluated and attach its image URLs or other evidence:

```python
def prepare_render(model_name, row, response):
    # Your renderer verifies/reuses its own artifacts and arranges URL access.
    rendered = your_renderer(model_name, row["id"], response)
    return {"render_urls": rendered.urls, "render_revision": rendered.content_hash}


visual_judge = LMJudge(judge_client, judge.rubric, image_field="render_urls")
comparison = Benchmark(
    {"base": base, "trained": trained},
    visual_judge,
    prepare_record=prepare_render,
    preparation_revision="your-renderer-and-verifier-version",
)
```

The callback receives the model alias, a copy of the original row, and the exact
generated response. Return a mapping of additional judgment fields. The callback
cannot replace the canonical prompt, response or record ID. A revision is
required and participates in the report and judgment identity. Other ancillary
fields may be enriched or replaced, so preserve fair reference evidence across
models. No renderer, upload, public URL or model-specific image is chosen
implicitly.

Preparation runs serially and reruns on resume so your renderer can verify its
artifacts; make the callback idempotent and reuse its own verified outputs. A
preparation failure is counted separately, with no fabricated score. Successful
generations remain cached even when rendering or judging fails. Changing the
preparation revision reruns judgments while retaining those generations.

## Recovery without repeated model generation

The output directory contains:

- `generations.jsonl`: one durable generation observation per completed call,
  including exact response bytes and their SHA-256 hash.
- Separate judgment journals for the model aliases.
- `benchmark.json`: the latest comparison summary.

Generation identity covers the full input record, selected prompt, common system
prompt, model alias, and model revision/configuration. Successful cached outputs
are checked before reuse. Changing the judge reruns judging while reusing exact
generations; changing the input or generator identity creates new generations.
Failed generations retry on a later invocation. Failed judgments retry without
regenerating successful responses. Unknown judgments are reused unless
`retry_unknown=True` is explicitly selected.

Only a bounded queue of generation calls is submitted, and one coordinator
appends and fsyncs completed observations. Generation and judging phases use the
configured worker limit separately. One process holds the benchmark-directory
lock. An incomplete final generation line is discarded on recovery; a malformed
completed line or a mismatched response hash stops recovery without discarding
existing observations. Judgment-journal locking and recovery follow the
[judging guide](judging.md).

These journals contain generated content and criterion reasons. Keep them in a
private experiment directory; they are not library source or public package
artifacts. Raw exception bodies and credential configuration are not saved.
No independent cloud-storage durability guarantee is implied by filesystem fsync.

Tests use controlled synthetic clients. They establish comparison accounting,
concurrency and recovery behavior, not new model benchmark results.

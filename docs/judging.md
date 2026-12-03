# Dataset judgments and rankings

Choose the model endpoint, deployed model revision, rubric, input records and
output location explicitly. The library supplies concurrency, structured score
validation, exact resume matching, and deterministic selection. It does not
select a model or make its judgments reliable by itself.

```python
from times_colab_helpers import (
    ChatClient,
    Criterion,
    Rubric,
    LMJudge,
    DatasetJudge,
    top_k,
)

client = ChatClient(
    endpoint="http://localhost:8080/v1/chat/completions",
    model="your-served-model",
    revision="your-deployment-version",
    # api_key_env="JUDGE_API_KEY",  # When this endpoint needs authentication.
    generation={"temperature": 0},
    timeout=300,
)
rubric = Rubric(
    criteria=(
        Criterion("correctness", "Is the answer factually correct?", maximum=5, weight=3),
        Criterion("completeness", "Does it address every requested item?", maximum=5),
    ),
    instructions="Use the reference answer when supplied. Mark missing evidence unknown.",
    revision="quality-rubric-1",
)
evaluator = DatasetJudge(LMJudge(client, rubric), workers=8)
rows = [
    {"id": "example-1", "prompt": "What is 2 + 2?", "answer": "4", "reference": "4"},
    {"id": "example-2", "prompt": "What is 2 + 2?", "answer": "5", "reference": "4"},
]
observations = evaluator.run(rows, output_path="./experiment/judgments.jsonl")
selected = top_k(observations, 512, minimum_score=0.8)
selected_ids = {row.record_id for row in selected}
training_rows = [row for row in rows if str(row["id"]) in selected_ids]
```

The endpoint is the complete chat-completions URL. No hosted provider is chosen
automatically. `api_key_env` names an environment variable read only when making
a request; pass no credential value in configuration or a URL. Responses must
contain exactly one completed text choice with `finish_reason="stop"`.
Truncation, filtering, tool calls and malformed responses are errors.

`generation` passes explicit inference settings to the selected server. The
client adds no token cap. Timeouts, retries and maximum HTTP response size are
configurable. Only transport failures, HTTP 408/429 and 5xx responses are retried,
up to `max_attempts`; redirects are rejected. Optional `response_format` can be
supplied for servers supporting JSON mode. Compatibility and constrained-output
support depend on the selected server and model. The HTTP shape follows the
[llama.cpp chat-completions endpoint](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1chatcompletions-openai-compatible-chat-completions-api).

## Local models and other providers

Implement the `ModelClient` protocol, or wrap your own inference function:

```python
from times_colab_helpers import FunctionClient

client = FunctionClient(
    function=your_complete_function,  # Receives messages; returns complete final text.
    revision="model-and-inference-config-v3",
    configuration={"temperature": 0, "prompt_template_revision": "2"},
)
```

Your function owns loading, tokenization, device placement and any batching.
It must raise for truncated output rather than return it as complete. It must
be thread safe when `workers > 1`; choose one worker for an implementation that
requires serial access. Credentials belong in your secret provider, not the
configuration dictionary. Any change to model bytes or behavior-changing
settings requires a new explicit revision. The library cannot independently
detect a mutable deployment behind an unchanged model name.

## Scoring and missing evidence

Each criterion declares a finite range and a positive weight. The model must
return a numeric score within that range, or `null` for insufficient evidence,
with a short evidence-based reason. No private chain of thought is requested.

A complete result has a weighted normalized score between 0 and 1. Any unknown
criterion makes the overall result `unknown` with `score=None`; known criterion
observations are retained. Transport failures and invalid formatting produce
`error` with no numeric score. These outcomes do not become zero scores or ties.

`rank_results` rejects mixed judge identities and duplicate record IDs, excludes
unknown/errors, and sorts score ties by record ID. `top_k` returns **up to** k
eligible records, so requesting 512 from a set containing fewer valid scores
does not silently admit unjudged records. Rank within a meaningful comparison
group: scores from unrelated tasks can have different empirical difficulty even
under the same rubric.

## Images, rendered outputs and object checklists

Use an image-capable model and set `image_field` explicitly:

```python
visual_judge = LMJudge(client, rubric, image_field="render_urls")
observation = visual_judge.judge(
    {
        "id": "scene-1",
        "prompt": "Show a red cube beside a blue sphere.",
        "required_objects": ["red cube", "blue sphere"],
        "render_urls": ["https://your-image-host.example/render-1.png"],
        "render_revision": "sha256-or-other-immutable-content-version",
    }
)
```

The request contains the record text followed by actual `image_url` content
blocks. Every record must provide a nonempty list of HTTP(S) URLs under that
field. Embedded credentials, inline encoded images, and local-file URLs are
rejected. No file is uploaded or made public by this helper. The selected model
server must be able to access the supplied images, including any access controls
you arrange. Local-image inference can instead use a caller-owned `FunctionClient`.

Use a rubric criterion for each required object or for a documented inclusion
checklist. A missing or unrecognizable object can be scored according to that
criterion; unavailable visual evidence stays unknown. The helper does not claim
that a model's object recognition is ground truth.

The image-field choice participates in judge identity. Include an immutable
image-content revision in each record: the helper cannot detect bytes changing
behind an unchanged URL. Text-only pairwise comparison rejects a visual judge
explicitly; score and rank visual records instead. For base-versus-trained
render comparisons, prepare each model's own rendered evidence rather than
reuse one image for every output.

## Resume and concurrency

Every row needs a unique string or integer ID; select a different field with
`id_key="your_id_column"`. Inputs must be JSON-compatible. Return order follows
input order, while the JSONL journal records completion order. At most twice the
worker count is submitted at once. Set workers according to the actual model
server capacity; the library does not infer GPU batching performance.

Resume matches the complete row content, rubric, client revision and generation
configuration. Changing any of them creates a new observation. Errors are
retried on subsequent calls; unknown observations are reused unless you set
`retry_unknown=True`. Progress callbacks receive `(judgment, reused)`.

Only judgments, reasons, hashes and record IDs are saved; raw input records and
raw model responses are omitted. Reasons can still quote dataset content, so
the journal is experiment data and should stay in your chosen private output
location. Known environment secrets are redacted from reasons and diagnostics.

One coordinator writes and fsyncs each complete JSONL line. An exclusive lock
prevents concurrent writers. After a process crash, inspect the lock and remove
it only after confirming the old writer is no longer active. A partial final
line is discarded on resume; a malformed newline-terminated record stops
recovery without discarding existing observations. `resume=False` requires an
empty/new output file. Filesystem readback and fsync are not an independent
cloud-storage durability guarantee.

## Pairwise comparisons

```python
comparison = evaluator.judge.compare(left_record, right_record)
print(comparison.winner)  # left, right, tie, or unknown
```

The judge evaluates both candidate orders. The result is accepted only when both
observations agree after mapping the order back. Disagreement, missing evidence,
or a failed observation yields `unknown`. This check can reveal position bias;
it does not prove that the winning answer is correct.

The test suite uses synthetic responses and a real local HTTP fixture. Those
checks verify protocol handling and orchestration, not the quality of a deployed
judge or the results of a real model benchmark.

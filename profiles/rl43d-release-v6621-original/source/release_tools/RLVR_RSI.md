# HTML validity and render feedback experiment

This is a runnable first RL/RSI experiment for the existing full-parameter
step256 model. It lives in the same Hugging Face repository as the model,
consumer harness, MCP tool and GGUF files.

[Open the Run all Colab](https://colab.research.google.com/drive/1fzOd77s6Fk1jwGK__dGHyj-Qf4Ur32Hd)

Select an **80 GB-class or larger BF16 NVIDIA GPU** and high system RAM. Click
**Runtime → Run all**. Allow access to your Hugging Face secret and mount Google
Drive when Colab asks. The default settings run the registered experiment; there
is no separate diagnostic-only cell to enable training.

## What runs

1. Verify all visible source cells and publish the consumer/MCP amendment to the
   existing private model repo. The original native weights and GGUF stay intact.
2. Check GPU capacity, mount Drive and verify a small write/readback.
3. Install the isolated RL environment. Reuse completed package downloads,
   browser installation and native kernels; show progress while work continues.
4. Load the exact step256 policy and frozen
   `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` base revision
   `1f09ddcc1a0ea45751ae0dfe2af20d533168c46f`.
5. Check the actual HTML/JS/render tools, then calibrate the MiMo visual judge on
   controlled scenes with missing objects, wrong counts/colors and a misleading
   visible instruction label.
6. Compile itemized requirements from each prompt, audit coverage in a separate
   MiMo call, and freeze the checklists before any policy attempts.
7. Compare the base and starting trained model on four new held-out prompts.
8. Run eight training prompt groups, four sampled attempts per group, and up to
   eight genuine full-parameter optimizer updates. Evaluate the resulting policy
   on the same held-out prompts.
9. Save a compact, provenance-bound report in this Hugging Face repository.
   Checkpoints, optimizer state, raw attempts and renders stay on the owner's
   Google Drive under `MyDrive/RL43D_RLVR_RSI/<experiment_id>/`.

This pilot is separate from the original frozen scientific benchmark. Its
four-prompt held-out comparison is a small diagnostic, not a broad quality claim.
The base judge remains frozen for the round; automatic judge promotion and
recursive improvement have not been demonstrated.

## What earns reward

The response must contain one closed thinking block followed by exactly one
fenced HTML document, with no extra final prose. Actual token IDs determine the
thinking length. A valid envelope alone does not pass: the Nu HTML checker,
Acorn JavaScript parser, restricted Chromium renderer and nonblank-frame checks
must also succeed.

MiMo receives the prompt, frozen itemized checklist and actual PNG renders. It
does not receive the policy's source code or thinking. Every required object,
count, attribute and relation must receive supported, sufficiently confident
approval. Unknown or failed infrastructure results are excluded from the entire
reward and from the group statistics. A confidently wrong output gets `-1`.

For an accepted output, let `t` be its thinking-token count, `C` its code-span
consistency score and `J` its visual quality score, each score in `[0,1]`:

```text
reward = 2
       + 0.05 * C
       + 0.05 * min(t / 16384, 1)
       - 0.25 * max(t / 16384 - 1, 0)^2
       + 0.25 * J
```

The positive thinking bonus stops growing at **16,384 tokens**. The penalty
begins immediately after that threshold and grows quadratically. It starts
slightly and becomes increasingly strong. These are experimental coefficients,
not empirically established optimal values. A positive length bonus can reward
padding, so the report also records acceptance and token usage.

Trace matching uses meaningful JavaScript AST spans from the final document,
preserving identifiers, operators and literal values. Repeating snippets cannot
multiply the score. This implementation does not claim HTML/CSS AST matching or
proof that the model's explanation caused its answer.

## Training and resource limits

The implementation performs one on-policy, group-relative policy-gradient
update per useful prompt group. It uses full BF16 native parameters, activation
checkpointing, AdamW8bit, a chunked output head and actual batched rollouts. It
does not implement multi-epoch clipped PPO or silently substitute LoRA.

Unknown rewards are removed before normalization. All-invalid, equal-reward or
insufficiently scorable groups produce no update. Four consecutive unusable
groups finish the pilot with an explicit `no_learning` result and a reported reason.
That is a completed measurement with zero optimizer updates, not a runtime crash or a claim of improvement. The workflow does not secretly
resample until it finds a favorable result.

The initial experiment has an explicit **six-hour active experiment budget**,
including its judging and evaluation, with time reserved for saving. Setup and
downloads are separate. This is a ceiling, not an estimated completion time.
The registered RL attempt limits are 65,536 total output tokens and 49,152
thinking tokens. They are experiment settings, **not MCP defaults**. A limit-hit
response is never repaired into a successful sample.

At most two complete recovery checkpoints are retained, with atomic pointers,
file inventories and readback hashes. The original step256 checkpoint is never
part of that retention set. An interrupted Run all reuses this experiment's
verified artifacts and latest complete checkpoint. A completed run does not
repeat training simply because Run all was selected again.

## MCP output length

`generate_scene_html(description)` now uses the verified model's remaining
configured context after the prompt by default. There is no fixed 8,192-token
output limit or default generation timer. EOS and the real context boundary
still apply. Explicit operator token/time budgets remain available and are
recorded. GGUF context capacity can be explicitly sized for the available
hardware; a full context window needs enough memory.

A successful MCP result contains only the HTML document. It does not return the
thinking block, markdown fence, source archive or an encoded document. Failed or
truncated attempts remain errors.

## Verification status

The source package has local contract tests, actual CPU optimizer/checkpoint
tests, real HTML/JS checker tests and real Chromium render checks. The installer
was exercised on a fresh and an interrupted CPU environment. The full 9.4B GPU
training run and MiMo visual calibration must still be established by the
Colab's own execution records. The notebook retains its output, and the final
report distinguishes completed, no-learning and failed experiments.

Neither a passing CPU test nor a private source upload is presented as a trained
RL result. The released model is not automatically replaced by this experiment.

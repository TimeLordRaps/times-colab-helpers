# Evaluation and session helpers

All of these use the standard library only. None of them downloads, installs,
authenticates or publishes on import.

## Intervals

```python
from times_colab_helpers import bootstrap_interval, difference_interval, wilson_interval

wilson_interval(0, 1100)  # an upper bound above zero, even with no hits
bootstrap_interval(flags, groups=prompt_ids)  # resample prompts, not single samples
difference_interval(filtered_flags, unfiltered_flags, paired=True)
```

## Check a judge before trusting it

```python
from times_colab_helpers import agreement_report, require_agreement

report = agreement_report(human_labels, judge_labels, positive={2})
require_agreement(report, min_positive_kappa=0.6, min_recall=0.8)  # raises if unmet
```

Kappa alone can look acceptable while a judge misses half of the positive class,
so gate on recall too. The gate also fails when the reference holds fewer than ten
positive items (`min_reference_positive`). To collect human labels without showing the labeller which
model wrote a text:

```python
from times_colab_helpers import blind_label_sheet, read_labels

blind_label_sheet(records, "sheet.jsonl", "key.json")  # fill in "label" in sheet.jsonl
pairs = read_labels("sheet.jsonl", "key.json", allowed={0, 1, 2})
```

Keep `key.json` away from whoever labels.

## Share a GPU and cap the hours

```python
from times_colab_helpers import TimeBudget, wait_for_gpu

wait_for_gpu(40 * 2**30, timeout=3600)  # raises GPUBusyError if it never frees up
budget = TimeBudget("/content/drive/MyDrive/run/budget.json", 12 * 3600)
for job, estimate in queue:
    if not budget.fits(estimate):
        break
    job()
    budget.save()
```

`wait_for_gpu` only reads `nvidia-smi`. It cannot see other virtual machines, so a
second Colab runtime with its own GPU does not count against you.

## Read large files off a flaky mount

```python
from times_colab_helpers import resumable_copy

resumable_copy("/content/drive/MyDrive/run/tokens.bin", "/content/tokens.bin")
```

## Upload privately and audit visibility

Requires the `hub` extra.

```python
from huggingface_hub import HfApi
from times_colab_helpers import upload_private, visibility_report

upload_private(HfApi(), "account/model", "export/", commit_message="Add weights")
visibility_report(["account/model"], api=HfApi(), anonymous_api=HfApi(token=False))
```

`upload_private` refuses a repository that is already public, scans text files for
tokens, email addresses and user folder paths (pass `skip_scan` for a file that
legitimately holds them, such as web text), and compares every file's hash
after uploading. There is deliberately no function that makes anything public.

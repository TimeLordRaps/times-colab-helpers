"""Resumable comparisons of explicit models under one fixed language-model judge.

Generations and judgments have separate journals. A failed judgment therefore
does not discard an expensive successful generation. Reported pair deltas use
only records with complete scores for both models.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json
from .clients import ModelClient, canonical_json, identity_hash, safe_error
from .judging import DatasetJudge, Judgment, LMJudge


@dataclass(frozen=True)
class BenchmarkResult:
    """Observed comparison summary, not a claim of statistical superiority."""

    report: Mapping[str, Any]
    report_path: Path

    @property
    def status(self) -> str:
        return str(self.report["status"])


@dataclass(frozen=True)
class _Generation:
    identity: str
    model: str
    model_identity: str
    record_id: str
    status: str
    response: str | None
    response_sha256: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "times-colab-helpers.benchmark-generation.v1", **asdict(self)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> _Generation:
        data = dict(value)
        if data.pop("schema", None) != "times-colab-helpers.benchmark-generation.v1":
            raise ValueError("Unknown generation journal schema.")
        result = cls(**data)
        if (
            not all(isinstance(x, str) and x for x in (result.model, result.record_id))
            or not isinstance(result.identity, str)
            or not re.fullmatch(r"[0-9a-f]{64}", result.identity)
            or not isinstance(result.model_identity, str)
            or not re.fullmatch(r"[0-9a-f]{64}", result.model_identity)
            or result.status not in {"generated", "error"}
            or (result.error is not None and not isinstance(result.error, str))
        ):
            raise ValueError("Malformed generation observation.")
        if result.status == "generated":
            if (
                not isinstance(result.response, str)
                or not result.response.strip()
                or result.response_sha256 != hashlib.sha256(result.response.encode("utf-8")).hexdigest()
                or result.error is not None
            ):
                raise ValueError("Generated response failed byte verification.")
        elif result.response is not None or result.response_sha256 is not None or not result.error:
            raise ValueError("Failed generation has inconsistent fields.")
        return result


@contextmanager
def _exclusive(directory: Path) -> Iterator[None]:
    lock = directory / ".benchmark.lock"
    if lock.is_symlink():
        raise ValueError("Benchmark lock cannot be a symbolic link.")
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("Another benchmark is writing to this directory.") from None
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError("Another benchmark is writing to this directory.") from None
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def _generations(path: Path) -> Iterator[tuple[dict[str, _Generation], Callable[[_Generation], None]]]:
    """Opened only under the enclosing benchmark lock; verify all completed lines."""
    if path.is_symlink():
        raise ValueError("Generation journal cannot be a symbolic link.")
    cache: dict[str, _Generation] = {}
    valid_size = 0
    if path.exists():
        if not path.is_file():
            raise ValueError("Generation journal must be a regular file.")
        with path.open("rb") as stream:
            for raw in stream:
                if not raw.endswith(b"\n"):
                    break
                try:
                    result = _Generation.from_dict(json.loads(raw))
                except (TypeError, ValueError, KeyError):
                    raise ValueError(
                        "Generation journal has a corrupt completed record; nothing was discarded."
                    ) from None
                cache[result.identity] = result
                valid_size += len(raw)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "r+b") as stream:
        stream.truncate(valid_size)
        stream.seek(valid_size)

        def append(result: _Generation) -> None:
            stream.write((canonical_json(result.to_dict()) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            cache[result.identity] = result

        yield cache, append


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class Benchmark:
    """Compare caller-selected models using identical prompts and one frozen judge.

    Client identities and the rubric are fixed when constructing this object.
    Recreate the benchmark after changing them. ``workers`` bounds simultaneous
    generation calls and simultaneous judge calls; the phases run separately.
    """

    def __init__(
        self,
        models: Mapping[str, ModelClient],
        judge: LMJudge,
        *,
        workers: int = 4,
        system_prompt: str | None = None,
        prepare_record: Callable[[str, Mapping[str, Any], str], Mapping[str, Any]] | None = None,
        preparation_revision: str | None = None,
    ) -> None:
        if not isinstance(models, Mapping) or not models:
            raise ValueError("Provide at least one named model client.")
        if not all(isinstance(name, str) and name.strip() for name in models):
            raise ValueError("Model aliases must be nonempty strings.")
        if not all(
            isinstance(client, ModelClient) and isinstance(client.identity, str) and client.identity
            for client in models.values()
        ):
            raise TypeError("Every model must implement ModelClient with an explicit identity.")
        if not isinstance(judge, LMJudge) or type(workers) is not int or workers < 1:
            raise ValueError("Provide an LMJudge and a positive integer worker count.")
        if system_prompt is not None and (not isinstance(system_prompt, str) or not system_prompt.strip()):
            raise ValueError("system_prompt must be nonempty text or None.")
        if prepare_record is not None:
            if (
                not callable(prepare_record)
                or not isinstance(preparation_revision, str)
                or not preparation_revision.strip()
            ):
                raise ValueError("A preparation callback requires an explicit nonempty preparation_revision.")
        elif preparation_revision is not None:
            raise ValueError("preparation_revision requires a preparation callback.")
        self.models = dict(models)
        self.judge = judge
        self.workers = workers
        self.system_prompt = system_prompt
        self.prepare_record = prepare_record
        self.preparation_revision = preparation_revision
        self._preparation_state = (prepare_record, preparation_revision)
        self._model_identities = {name: client.identity for name, client in self.models.items()}
        self._judge_state = (judge.identity, judge.client.identity, judge.rubric.identity, judge.image_field)

    def _check_frozen(self) -> None:
        if (
            self.prepare_record is not self._preparation_state[0]
            or self.preparation_revision != self._preparation_state[1]
        ):
            raise ValueError("Preparation callback changed; create a new Benchmark.")
        if {name: client.identity for name, client in self.models.items()} != self._model_identities:
            raise ValueError("Model identities changed; create a new Benchmark.")
        if (
            self.judge.identity,
            self.judge.client.identity,
            self.judge.rubric.identity,
            self.judge.image_field,
        ) != self._judge_state:
            raise ValueError("Judge or rubric changed; create a new Benchmark.")

    def _prepare(
        self, name: str, row: Mapping[str, Any], response: str, id_key: str, prompt_key: str
    ) -> dict[str, Any]:
        prepared = {**row, "prompt": row[prompt_key], "response": response}
        if self.prepare_record is None:
            return prepared
        self._check_frozen()
        extra = self.prepare_record(name, json.loads(canonical_json(row)), response)
        self._check_frozen()
        if not isinstance(extra, Mapping):
            raise TypeError("Preparation callback must return a mapping of judgment fields.")
        for key in {"prompt", "response", id_key}:
            if key in extra and extra[key] != prepared[key]:
                raise ValueError("Preparation cannot replace the canonical prompt, response or record ID.")
        prepared.update(extra)
        reserved = "_benchmark_preparation_revision"
        if reserved in prepared and prepared[reserved] != self.preparation_revision:
            raise ValueError("Preparation returned conflicting revision metadata.")
        prepared[reserved] = self.preparation_revision
        return json.loads(canonical_json(prepared))

    def _generation_identity(self, name: str, row: Mapping[str, Any], prompt_key: str, record_id: str) -> str:
        return identity_hash(
            {
                "protocol": "benchmark-text-generation-v1",
                "model_alias": name,
                "client": self._model_identities[name],
                "row": row,
                "prompt_key": prompt_key,
                "record_id": record_id,
                "system_prompt": self.system_prompt,
            }
        )

    def _generate(self, name: str, row: Mapping[str, Any], record_id: str, prompt_key: str) -> _Generation:
        identity = self._generation_identity(name, row, prompt_key, record_id)
        model_identity = identity_hash({"client": self._model_identities[name]})
        try:
            self._check_frozen()
            messages = []
            if self.system_prompt is not None:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": row[prompt_key]})
            response = self.models[name].complete(messages)
            self._check_frozen()
            if not isinstance(response, str) or not response.strip():
                raise ValueError("Missing complete text.")
            return _Generation(
                identity,
                name,
                model_identity,
                record_id,
                "generated",
                response,
                hashlib.sha256(response.encode("utf-8")).hexdigest(),
            )
        except Exception as exc:  # noqa: BLE001 - record caller-model failures without raw exception data
            return _Generation(
                identity, name, model_identity, record_id, "error", None, None, safe_error(exc)
            )

    def run(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        output_dir: str | os.PathLike[str],
        id_key: str = "id",
        prompt_key: str = "prompt",
        retry_unknown: bool = False,
    ) -> BenchmarkResult:
        """Resume exact generations/judgments and save counts, means and paired deltas.

        Rows are frozen in memory for identical reuse across models. Only the
        selected prompt column is sent to each generator. All original fields,
        plus its generated ``response``, are sent to the judge. Model aliases
        are not added to judge inputs. Output journals are private experiment
        data and include generated responses; keep them out of public sources.
        """
        self._check_frozen()
        if not isinstance(id_key, str) or not id_key or not isinstance(prompt_key, str) or not prompt_key:
            raise ValueError("id_key and prompt_key must be nonempty column names.")
        if id_key in {"prompt", "response"} or id_key == prompt_key:
            raise ValueError("Use a distinct ID column other than the canonical prompt/response fields.")
        frozen_rows: list[dict[str, Any]] = []
        record_ids: list[str] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping) or id_key not in row or prompt_key not in row:
                raise ValueError("Every record needs the configured ID and prompt columns.")
            raw_id = row[id_key]
            if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)) or not str(raw_id):
                raise ValueError("Record IDs must be nonempty strings or integers.")
            record_id = str(raw_id)
            if record_id in seen:
                raise ValueError("Benchmark record IDs must be unique.")
            if not isinstance(row[prompt_key], str) or not row[prompt_key].strip():
                raise ValueError("Every generation prompt must be nonempty text.")
            seen.add(record_id)
            frozen_rows.append(json.loads(canonical_json(dict(row))))
            record_ids.append(record_id)
        if not frozen_rows:
            raise ValueError("A benchmark needs at least one input record.")
        root = Path(output_dir).expanduser().absolute()
        if root.is_symlink() or any(parent.is_symlink() for parent in root.parents):
            raise ValueError("Benchmark output must not use symbolic-link paths.")
        root.mkdir(parents=True, exist_ok=True)
        generated: dict[tuple[str, int], _Generation] = {}
        with _exclusive(root), _generations(root / "generations.jsonl") as (cache, append):
            tasks = iter(itertools.product(self.models, range(len(frozen_rows))))
            exhausted = False
            with ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix="benchmark-generate"
            ) as executor:
                pending: dict[Future[_Generation], tuple[str, int]] = {}
                try:
                    while pending or not exhausted:
                        while not exhausted and len(pending) < 2 * self.workers:
                            try:
                                name, index = next(tasks)
                            except StopIteration:
                                exhausted = True
                                break
                            row = frozen_rows[index]
                            identity = self._generation_identity(name, row, prompt_key, record_ids[index])
                            previous = cache.get(identity)
                            if previous is not None and previous.status == "generated":
                                if (
                                    previous.model != name
                                    or previous.record_id != record_ids[index]
                                    or previous.model_identity
                                    != identity_hash({"client": self._model_identities[name]})
                                ):
                                    raise ValueError(
                                        "Cached generation metadata does not match its identity."
                                    )
                                generated[(name, index)] = previous
                                continue
                            future = executor.submit(self._generate, name, row, record_ids[index], prompt_key)
                            pending[future] = (name, index)
                        if pending:
                            complete, _ = wait(pending, return_when=FIRST_COMPLETED)
                            for future in complete:
                                key = pending.pop(future)
                                result = future.result()
                                append(result)
                                generated[key] = result
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise
            self._check_frozen()
            per_model: dict[str, dict[str, Any]] = {}
            scores_by_model: dict[str, dict[str, float]] = {}
            for name in self.models:
                self._check_frozen()
                judge_rows = []
                preparation_errors = []
                generation_count = 0
                for index, row in enumerate(frozen_rows):
                    generation = generated[(name, index)]
                    if generation.status != "generated":
                        continue
                    generation_count += 1
                    assert generation.response is not None
                    try:
                        judge_rows.append(self._prepare(name, row, generation.response, id_key, prompt_key))
                    except Exception as exc:  # noqa: BLE001 - preparation failure cannot become a score
                        preparation_errors.append({"record_id": record_ids[index], "error": safe_error(exc)})
                self._check_frozen()
                journal_name = "judgments-" + identity_hash({"alias": name})[:16] + ".jsonl"
                judgments: list[Judgment] = DatasetJudge(self.judge, workers=self.workers).run(
                    judge_rows,
                    output_path=root / journal_name,
                    id_key=id_key,
                    retry_unknown=retry_unknown,
                )
                self._check_frozen()
                scores = {
                    result.record_id: result.score
                    for result in judgments
                    if result.status == "scored" and result.score is not None
                }
                scores_by_model[name] = scores
                per_model[name] = {
                    "model_identity": identity_hash({"client": self._model_identities[name]}),
                    "total_records": len(frozen_rows),
                    "generated": generation_count,
                    "generation_failures": len(frozen_rows) - generation_count,
                    "preparation_failures": len(preparation_errors),
                    "preparation_errors": preparation_errors,
                    "scored": len(scores),
                    "unknown": sum(result.status == "unknown" for result in judgments),
                    "judgment_errors": sum(result.status == "error" for result in judgments),
                    "mean_score": _mean(list(scores.values())),
                    "scored_fraction": len(scores) / len(frozen_rows),
                }
            comparisons = []
            for first, second in itertools.combinations(self.models, 2):
                first_scores, second_scores = scores_by_model[first], scores_by_model[second]
                shared = [
                    record_id
                    for record_id in record_ids
                    if record_id in first_scores and record_id in second_scores
                ]
                comparisons.append(
                    {
                        "first_model": first,
                        "second_model": second,
                        "total_records": len(frozen_rows),
                        "comparable_records": len(shared),
                        "missing_or_unscored_records": len(frozen_rows) - len(shared),
                        "comparison_complete": len(shared) == len(frozen_rows),
                        "first_mean_on_comparable": _mean([first_scores[key] for key in shared]),
                        "second_mean_on_comparable": _mean([second_scores[key] for key in shared]),
                        "mean_delta_second_minus_first": _mean(
                            [second_scores[key] - first_scores[key] for key in shared]
                        ),
                    }
                )
            incomplete = any(record["scored"] != len(frozen_rows) for record in per_model.values())
            report = {
                "schema": "times-colab-helpers.benchmark.v1",
                "status": "completed_with_incomplete_observations" if incomplete else "completed",
                "identity": identity_hash(
                    {
                        "rows": frozen_rows,
                        "models": self._model_identities,
                        "judge": self._judge_state,
                        "prompt_key": prompt_key,
                        "id_key": id_key,
                        "system_prompt": self.system_prompt,
                        "preparation_revision": self.preparation_revision,
                    }
                ),
                "judge_identity": self.judge.identity,
                "rubric_identity": self.judge.rubric.identity,
                "preparation_revision": self.preparation_revision,
                "total_records": len(frozen_rows),
                "models": per_model,
                "comparisons": comparisons,
                "winner_declared": False,
            }
            report_path = atomic_write_json(root / "benchmark.json", report)
        return BenchmarkResult(report, report_path)

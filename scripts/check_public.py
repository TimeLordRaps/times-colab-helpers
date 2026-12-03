"""Check the exact public source tree and Python distributions before release.

Reports contain paths and rule names, never the matching content. The optional
private denylist stays outside the project and contains SHA-256 fingerprints,
not credentials. This bounded scan complements review; it is not a proof that
every possible unknown or obfuscated secret has been found.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

MAX_FILE_BYTES = 20_000_000
SKIP_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
}
WEIGHT_SUFFIXES = {".safetensors", ".gguf", ".ckpt", ".pth", ".pt", ".bin"}
PRIVATE_NAMES = {
    "profiles",
    "_profiles",
    "credentials.json",
    "token.json",
    "secrets.toml",
}
TOKEN = re.compile(r"[A-Za-z0-9_-]{16,128}")
REPOSITORY = re.compile(r"(?=(?<![A-Za-z0-9_.-])([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))")
EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9_.+%-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.-])")
EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "example.invalid",
    "users.noreply.github.com",
}
RULES = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "github_token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{50,})\b"),
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{24,}\b"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "api_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b"),
    "google_access_token": re.compile(r"\bya29\.[A-Za-z0-9_-]{30,}\b"),
    "drive_or_colab_destination": re.compile(
        r"(?:drive\.google\.com/(?:drive/(?:u/\d+/)?folders/|file/d/)|"
        r"colab\.research\.google\.com/drive/)[A-Za-z0-9_-]{20,128}"
    ),
    "literal_drive_destination": re.compile(
        r"[\"'](?:drive_file_id|drive_folder_id|folder_id)[\"']\s*[:=]\s*[\"'][A-Za-z0-9_-]{25,128}[\"']"
    ),
    "credential_in_url": re.compile(r"https?://[^/\s'\"]+:[^/@\s'\"]+@[^/\s'\"]+(?:/[^\s'\"]*)?"),
    "opaque_encoded_literal": re.compile(r"[\"'][A-Za-z0-9+/=_-]{2048,}[\"']"),
    "encoded_source_execution": re.compile(
        r"\b(?:exec|compile)\s*\(\s*(?:base64\.(?:b64decode|b85decode|a85decode)|zlib\.decompress)"
    ),
}
# Exact, visibly synthetic values may occur only in tests. This is not a
# general annotation escape hatch and never overrides the private denylist.
SYNTHETIC_TEST_VALUES = {
    "hf_" + "0" * 32,
    "ghp_" + "0" * 40,
    "sk-" + "0" * 32,
    "https://user:password@" + "example.com/x",
    "https://user:password@" + "example.invalid/v1",
}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def safe_archive_name(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and "\\" not in name


def members(target: Path):
    """Yield name/bytes without extracting archives or following symlinks."""
    if target.is_dir():
        for path in sorted(target.rglob("*")):
            relative = path.relative_to(target)
            if any(part in SKIP_DIRECTORIES for part in relative.parts):
                continue
            if path.is_symlink():
                yield relative.as_posix(), None, "source_symlink"
            elif path.is_file():
                if path.stat().st_size > MAX_FILE_BYTES:
                    yield relative.as_posix(), None, "oversize_file"
                else:
                    yield relative.as_posix(), path.read_bytes(), None
    elif zipfile.is_zipfile(target):
        with zipfile.ZipFile(target) as archive:
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                mode = entry.external_attr >> 16
                if not safe_archive_name(entry.filename) or mode & 0o170000 == 0o120000:
                    yield entry.filename, None, "unsafe_archive_member"
                elif entry.file_size > MAX_FILE_BYTES:
                    yield entry.filename, None, "oversize_file"
                else:
                    yield entry.filename, archive.read(entry), None
    elif tarfile.is_tarfile(target):
        with tarfile.open(target) as archive:
            for entry in archive.getmembers():
                if not safe_archive_name(entry.name) or entry.issym() or entry.islnk():
                    yield entry.name, None, "unsafe_archive_member"
                elif entry.isfile():
                    if entry.size > MAX_FILE_BYTES:
                        yield entry.name, None, "oversize_file"
                    else:
                        stream = archive.extractfile(entry)
                        assert stream is not None
                        yield entry.name, stream.read(), None
    else:
        yield target.name, target.read_bytes(), None


def load_denylist(path: Path | None, targets: list[Path]) -> dict[str, set[str]]:
    if path is None:
        return {}
    if not path.is_absolute() or not path.is_file():
        raise ValueError("The private denylist must be an existing absolute file outside the project.")
    resolved = path.resolve()
    for target in targets:
        if target.is_dir() and resolved.is_relative_to(target.resolve()):
            raise ValueError("The private denylist must remain outside every public source target.")
    raw = json.loads(path.read_text())
    entries = raw.get("entries", [])
    if not isinstance(entries, list) or not entries:
        raise ValueError("The private denylist has no fingerprint entries.")
    index: dict[str, set[str]] = {}
    for entry in entries:
        fingerprint = entry.get("sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError("Invalid private denylist fingerprint.")
        index.setdefault(fingerprint, set()).add(str(entry.get("category", "private_value")))
    return index


def scan_text(name: str, text: str, denylist: dict[str, set[str]]):
    findings = []
    exceptions = 0

    def finding(rule: str, start: int = 0):
        findings.append({"path": name, "line": text.count("\n", 0, start) + 1, "rule": rule})

    path = PurePosixPath(name)
    is_test = "tests" in path.parts
    if any(part in PRIVATE_NAMES for part in path.parts):
        finding("private_profile_or_configuration_path")
    if path.suffix.lower() in WEIGHT_SUFFIXES:
        finding("model_or_checkpoint_weights")
    if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
        finding("environment_secret_file")
    if path.suffix == ".log":
        finding("runtime_log")
    seen = set()
    for pattern in (TOKEN, REPOSITORY, EMAIL):
        for match in pattern.finditer(text):
            raw = match.group(1) if pattern is REPOSITORY else match.group()
            value = raw.lower() if "@" in raw else raw
            for category in denylist.get(digest(value), ()):
                key = (match.start(), category)
                if key not in seen:
                    finding("known_private_value:" + category, match.start())
                    seen.add(key)
    for rule, pattern in RULES.items():
        for match in pattern.finditer(text):
            if is_test and match.group() in SYNTHETIC_TEST_VALUES:
                exceptions += 1
                continue
            finding(rule, match.start())
    for match in EMAIL.finditer(text):
        if match.group().rsplit("@", 1)[1].lower() not in EMAIL_DOMAINS:
            finding("non_public_email", match.start())
    if path.suffix == ".ipynb":
        try:
            notebook = json.loads(text)
            if any(cell.get("outputs") for cell in notebook.get("cells", [])):
                finding("saved_notebook_outputs")
        except (ValueError, AttributeError):
            finding("invalid_notebook")
    return findings, exceptions


def redact_label(value: str, denylist: dict[str, set[str]]) -> str:
    """A problematic filename must not echo a credential into the report."""
    spans = []
    for pattern in (TOKEN, REPOSITORY, EMAIL):
        for match in pattern.finditer(value):
            group = 1 if pattern is REPOSITORY else 0
            raw = match.group(group)
            normalized = raw.lower() if "@" in raw else raw
            if digest(normalized) in denylist or (
                pattern is EMAIL and raw.rsplit("@", 1)[1].lower() not in EMAIL_DOMAINS
            ):
                spans.append(match.span(group))
    for pattern in RULES.values():
        spans.extend(match.span() for match in pattern.finditer(value))
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    for start, end in reversed(merged):
        value = value[:start] + "[redacted]" + value[end:]
    return value


def scan(
    targets: list[Path],
    private_denylist: Path | None = None,
    *,
    git_history: bool = False,
):
    index = load_denylist(private_denylist, targets)
    report = {
        "schema": "times-colab-helpers.public-artifact-check.v1",
        "targets": [],
        "findings": [],
        "synthetic_test_exceptions": 0,
        "private_fingerprints_loaded": len(index),
        "git_history_checked": [],
    }

    def check(name, data, error=None):
        safe_name = redact_label(name, index)
        name_findings, _ = scan_text(name, name, index)
        for finding in name_findings:
            if finding["rule"] not in {
                "private_profile_or_configuration_path",
                "model_or_checkpoint_weights",
                "environment_secret_file",
                "runtime_log",
                "invalid_notebook",
            }:
                report["findings"].append(
                    {"path": safe_name, "rule": "filename:" + finding["rule"], "line": None}
                )
        if error:
            report["findings"].append({"path": safe_name, "rule": error, "line": None})
            return
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            report["findings"].append({"path": safe_name, "rule": "uninspected_binary", "line": None})
            return
        findings, exceptions = scan_text(name, text, index)
        for finding in findings:
            finding["path"] = safe_name
        report["findings"].extend(findings)
        report["synthetic_test_exceptions"] += exceptions

    for target in targets:
        count = 0
        for name, data, error in members(target):
            count += 1
            check((target.name or target.resolve().name) + "/" + name, data, error)
        report["targets"].append({"path": str(target), "members_scanned": count})
        if git_history and target.is_dir() and (target / ".git").exists():
            commits = subprocess.check_output(
                ["git", "rev-list", "--all"], cwd=target, text=True
            ).splitlines()
            for commit in commits:
                metadata = subprocess.check_output(["git", "cat-file", "commit", commit], cwd=target)
                check("git-metadata/" + commit, metadata)
            objects = subprocess.check_output(
                ["git", "rev-list", "--objects", "--all"], cwd=target, text=True
            )
            blob_count = 0
            for record in objects.splitlines():
                oid, _, name = record.partition(" ")
                kind = subprocess.check_output(["git", "cat-file", "-t", oid], cwd=target, text=True).strip()
                if kind == "blob":
                    blob_count += 1
                    check(
                        "git-history/" + name,
                        subprocess.check_output(["git", "cat-file", "blob", oid], cwd=target),
                    )
            report["git_history_checked"].append(
                {"path": str(target), "commits": len(commits), "blobs": blob_count}
            )
    report["counts"] = dict(Counter(item["rule"] for item in report["findings"]))
    report["passed"] = not report["findings"]
    report["scope"] = (
        "Exact supplied files and optional reachable local Git history; excluded build/cache directories "
        "are not release inputs. Remote visibility, unreachable objects, Actions logs/artifacts, and "
        "unknown obfuscation require separate review."
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", type=Path)
    parser.add_argument("--private-denylist", type=Path)
    parser.add_argument("--git-history", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        result = scan(args.targets, args.private_denylist, git_history=args.git_history)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        # Paths/error text could themselves contain a private value; do not echo them.
        result = {
            "passed": False,
            "error": type(exc).__name__,
            "detail": "Public check could not complete.",
        }
    output = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.write_text(output)
    print(output, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

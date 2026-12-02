# Changelog

## 0.1.1 — 2026-12-02

- Separate the private native manifest from public distribution artifacts.
- Add verified external profile bindings to the Python API and CLI.
- Preserve the exact 52-file runtime tree and registered experiment identity.
- Fix source rematerialization after an owned virtual environment exists.
- Normalize Windows profile paths to the portable manifest format and verify
  process output using each platform's native line endings.
- Complete private GitHub source migration and refresh the owner Colab.

## 0.1.0 — 2026-12-02

- Extract Colab orchestration into an installable, dependency-light package.
- Add typed runtime, environment, artifact, checkpoint and profile APIs.
- Expose native scenes, rendering, MCP, GGUF, benchmark and RL/RSI adapters.
- Preserve remaining-context generation defaults and HTML-only MCP success.
- Retain exact historical scientific sources through a separate private profile.
- Replace the bundled benchmark mirror's personal Drive folder constant with
  explicit runtime configuration and a separately versioned source manifest.
- Add a small Colab entry point, documentation, CPU tests, packaging checks,
  GitHub Actions CI and an explicit trusted-publishing workflow.

This extraction does not claim a new GPU experiment or completed model benchmark.

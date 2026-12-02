# Instructions for an agent consuming this repository

Read `release_tools/README.md` and `release_tools/release_status.json` before claiming a component exists. Keep the model private unless the owner explicitly changes that requirement.

Use `generate_scene_html(description)` through the local stdio MCP server for a complete scene document. A successful response has one HTML text block. Check the MCP error flag; never turn an error, truncated result, or partial file into a successful scene. Native and GGUF model selection belongs in the server configuration. The tool does not accept arbitrary filesystem paths, shell commands, endpoints, or API keys.

Install once from this HF repository. `python release_tools/setup_extensions.py --native` prepares native inference plus MCP. For downloaded GGUF artifacts use setup without `--native`; use the exact published native tokenizer assets. Generate client configuration with `.venv-release/bin/python -m release_tools.mcp_server --backend native --print-client-config`, substituting the Windows Python path where applicable.

Do not restart training to add release tools or benchmark reports. Reuse the original held-out base/candidate evidence with its exact source identities. Distinguish native quality, GGUF smoke validation, original judging, and a separately requested endpoint rejudge. Never invent scores for pending evidence, treat unknown judgments as ties, or claim an endpoint's weight bytes are attested just because its model name is recorded.

The canonical source is full native step256 with source manifest SHA256 `a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44`; HF native source commit is `545a8d84b8d17a48c73504442754134e7d13cc16`. Keep both identities rather than replacing one with the other.

Keep raw attempts and provenance. Check `gguf/RECIPE_SHA/gguf_manifest.json` before selecting a GGUF artifact. Use the provided canonical-token-ID GGUF path; raw third-party llama.cpp text clients need the documented normalization/template correction.

Generation defaults to EOS or the remaining verified model context, with no fixed 8,192-token cap and no default wall-clock generation limit. Optional owner budgets are explicit `--max-new-tokens`, `--max-seconds`, and (GGUF only) `--context-size`. Client cancellation must terminate the owned worker; keep partial or limit-ended answers as errors. The included client has no hidden read timeout.

Rendering generated HTML is separate from complete-document generation. Prefer the included restricted renderer, which pins Three.js and blocks arbitrary network access. Enable `--validate-render` on the MCP server when callers require actual local render success. It still does not establish semantic quality.

Only explicitly requested `benchmark rejudge` starts endpoint judge requests. Do not add hidden retries, extra generations, cloud jobs, automatic purchases, public visibility changes, or checkpoint uploads. Existing Drive recovery and the original scientific run remain separate from additive release publication.

## Explicit RL/RSI experiment

The owner authorized adding the separate RL/RSI experiment in V6.6.21. The
Colab defaults now invoke it after the private consumer/MCP source update. This
authorization does not make consumer setup or MCP inference start training.
Read `RLVR_RSI.md`, use the declared `rlvr_config.json`, preserve the frozen
base judge and checkpoint identities, and save all full recovery state to
Google Drive. Never promote experimental weights or a new judge automatically.
Report no-learning, unknown evidence, and an interrupted evaluation distinctly.

# Public library development

Develop a general-purpose Python library for model training, dataset judging and ranking, reinforcement learning, recursive improvement orchestration, and recoverable Colab workflows. No model, account, repository, dataset or experiment is selected implicitly.

Keep imports lightweight and free of installation, network, authentication, model execution, training, mounting, or publication side effects. Heavy backends are optional and imported only by explicit execution. Credentials must come from caller-managed environment or a secret provider and must not appear in persisted configuration, diagnostics, or public examples.

Do not copy private profiles, Drive IDs, owner model/checkpoint references, campaign metadata, notebooks with private destinations, or existing Git history into this public source tree. No opaque encoded source payloads. Preserve third-party licenses for reused code.

Tests must distinguish mocked backend contracts, real CPU execution, and live GPU/model evidence. Do not run paid model training for packaging validation. Never change repository visibility or publish to PyPI without checking the exact public artifacts and publication scope. The user authorized a public general-purpose library; private model and experiment data remain private.

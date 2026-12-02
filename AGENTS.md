# Development instructions

This repository develops `times-colab-helpers`, imported as `times_colab_helpers`.
The package import must remain lightweight and free of external side effects.
Use explicit API/CLI actions for installation, authentication, mounting, model
execution, training, publication and cleanup.

The owner explicitly requested this GitHub/package extraction on 2026-12-02.
Older profile instructions about avoiding a GitHub bootstrap apply to their
historical delivery, not to development of this requested library. Consumer
model releases must still include their complete runnable harness in the same
Hugging Face repository. Keep the model private and full checkpoints on Drive.

`src/times_colab_helpers/_profiles` contains readable backend source and exact
byte manifests. Do not reformat these sources. Changes require an explicit
amendment, updated inventories and tests of scientific identity consequences.
`profiles/` contains private historical replay material. Never include it in
wheel/sdist artifacts or change repository visibility as part of routine work.

Never claim fixture tests are live model inference, GPU training, remote
publication, completed benchmarks or independent Drive durability verification.
Keep unknown judgments and incomplete runs distinct from success.

Run the test suite, lint, build both artifacts, inspect distribution contents,
and test installation from the wheel before delivering packaging changes.
Do not start paid training merely to test package refactoring.

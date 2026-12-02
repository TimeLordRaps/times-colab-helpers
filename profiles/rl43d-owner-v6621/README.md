# Private owner runtime configuration

This exact native source manifest contains the owner's Drive file and folder
identifiers. It remains in the private GitHub repository and private Drive
delivery, and is excluded from public wheels and source distributions.

Bind it explicitly before materializing the registered release profile:

```python
from times_colab_helpers import Profile

profile = Profile.bundled().with_external_files({
    "release_tools/native_source_manifest.json": "/path/to/native_source_manifest.json",
})
```

The original bytes are unchanged (SHA-256
`a6c8d6bbcce3aef96965600d5127579e306fcc46e2226553a4a000fda48dea44`).
Materialization recreates the exact 52-file backend tree. No renderer, model,
reward, training, or experiment identity is changed by moving this owner input
out of the public package.

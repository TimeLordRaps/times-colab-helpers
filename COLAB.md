# Run in a fresh Colab now

**[Open Times Colab Helpers — Run all](https://colab.research.google.com/drive/1V9rWrkVRC9SNW0QXWZxxuFR8SUHS1M3w)**

This private owner launcher installs the exact 0.1.1 wheel from Google Drive,
downloads the separate private native manifest, verifies both SHA-256 values,
and calls `ColabWorkflow.run_all()`. It requires ordinary
Google authorization and access to the private Hugging Face model. It does not
need a GitHub token or an already-published PyPI release.

- [Package wheel on Drive](https://drive.google.com/file/d/1rtTi1xVvJFYICesmL_0cJAL7sPC5rjFT/view)
- Wheel size: 539,118 bytes
- Wheel SHA-256: `a6c7466b505456ce0774ae4f24f5db1538d9434a1fa9fbb42fa9af16b6a4965a`
- Notebook: three cells, readable source, normal saved outputs enabled
- Checkpoints: `/content/drive/MyDrive/RL43D_RLVR_RSI`

Select the large GPU runtime appropriate for the existing full-parameter
experiment, enable the Colab `HF_TOKEN` secret, and choose **Runtime → Run all**.
Complete the normal Google authorization prompts when presented.

The launcher continues the registered experiment. It does not invoke the
historical full scientific replay or GGUF export by default. Those operations
have separate explicit APIs documented in the README and `docs/`.

The earlier V6.6.21 notebook is preserved. This smaller launcher is a new file.
This owner-specific page is excluded from the wheel and source distribution;
the portable PyPI example is `examples/fresh_colab_after_pypi.ipynb`.

The exact readable notebook is retained in `notebooks/owner_run_all.ipynb`.
This owner notebook is excluded from public Python distribution artifacts.

[Complete source archive on Drive](https://drive.google.com/file/d/1jFCoQqDWc2OFGYlNVIB4gKmakBQBM65i/view).

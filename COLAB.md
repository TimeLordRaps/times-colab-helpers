# Run in a fresh Colab now

**[Open Times Colab Helpers — Run all](https://colab.research.google.com/drive/1V9rWrkVRC9SNW0QXWZxxuFR8SUHS1M3w)**

This private owner launcher installs the exact 0.1.0 wheel from Google Drive,
verifies its SHA-256 and calls `ColabWorkflow.run_all()`. It requires ordinary
Google authorization and access to the private Hugging Face model. It does not
need a GitHub token or an already-published PyPI release.

- [Package wheel on Drive](https://drive.google.com/file/d/1k_CQwkqUDeyo3806aoDUWJyD9CvVFaUu/view)
- Wheel size: 541,921 bytes
- Wheel SHA-256: `d6213d92369e446c1f862832a5d6ef5b561d7fb6fecc35366182c0f568f6dda7`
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

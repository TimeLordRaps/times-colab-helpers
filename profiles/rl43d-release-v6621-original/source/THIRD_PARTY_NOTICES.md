# Third-party notices

## Bundled Three.js core module

This distribution includes the unmodified Three.js **0.160.0** core ES module
from the upstream **r160** release, together with its complete MIT license.

- Bundled module: `harness/assets/three_0.160.0.module.js`
- Module size: **1,272,972 bytes**
- Module SHA256: `76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495`
- Upstream source: <https://github.com/mrdoob/three.js/blob/r160/build/three.module.js>
- Exact download source: <https://raw.githubusercontent.com/mrdoob/three.js/r160/build/three.module.js>
- Copyright: **Copyright © 2010–2023 three.js authors**
- License: **MIT**, reproduced without changes in `harness/assets/THREE_LICENSE.txt`
- License source: <https://github.com/mrdoob/three.js/blob/r160/LICENSE>
- License size: **1,081 bytes**
- License SHA256: `852e0e8699169bf9f6fdc6bda3e682d078dcbc738b5d33e74df594721bff271d`

Both files were retrieved directly from the official upstream release and
verified on 2026-11-28. The module also matches the exact SHA256 and size used
by the original scene-generation and rendering workflow. The harness serves
these bundled bytes locally for the pinned module request; rendering does not
require a live Three.js CDN or access to the author's private evidence stores.

## Installed dependencies

Python dependencies and Chromium are obtained by the setup instructions from
their respective upstream package distributions. Their license files remain
part of those installed distributions. Browser binaries and the model's
upstream software dependencies are not embedded in the Three.js asset.

Model ancestry, training evidence, and model-specific license notices are
separate from this bundled browser-library notice and remain in the model
repository's existing provenance files.

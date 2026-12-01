# laws reference

`ref.py` runs PySINDy 2.0.0 (with scikit-learn 1.5.2 and scipy) on the Hudson's Bay lynx–hare
pelt counts and writes the fixtures the Rust tests compare against (`../src/testdata.rs`), the
page's example file (`data/lynx-hare.csv`) and `THIRD-PARTY-NOTICES`. It
asserts every golden value in the plan and ends with `FAILS: none`.

    uv venv -p 3.13 .venv && uv pip install -p .venv pysindy==2.0.0 scikit-learn==1.5.2 scipy
    nice .venv/bin/python -I reference/ref.py reference/hudson-bay-lynx-hare.csv

`page_check.py` checks the page in headless Chromium at widths 1400 and 390:

    nice uv run --with playwright python reference/page_check.py

## Sources and licences

- `hudson-bay-lynx-hare.csv`: copied unchanged from stan-dev/example-models,
  `knitr/lotka-volterra/hudson-bay-lynx-hare.csv` (code in that directory © 2017–2018 Trustees of
  Columbia University in New York, BSD-3-Clause). It came from Howard's notes, after MacLulich
  (1937) and Elton & Nicholson (1942). The BSD-3 text is in `THIRD-PARTY-NOTICES`.
- PySINDy (MIT, © Brian de Silva, Kathleen Champion, Markus Quade and contributors) is the
  specification for the ported parts; its licence is at the top of `src/stlsq.rs` and
  `src/deriv.rs` and in `THIRD-PARTY-NOTICES`.
- The Stan comparison values (a, b, c, d and the initial state) are posterior means from
  Carpenter's case study "Predator-Prey Population Dynamics: the Lotka-Volterra model in Stan"
  (2018).

# laws

SINDy (sparse identification of nonlinear dynamics) for a time series, following PySINDy 2.0.0.

This is the engine behind [laws](https://modlit.io/laws/), which runs in the browser as WebAssembly, with nothing to install. The write-up is at [modlit.io/projects/laws](https://modlit.io/projects/laws/): *Lynx and hare pelts give up a textbook law that runs two years slow*.

Rebuilt from [PySINDy](https://github.com/dynamicslab/pysindy).

## How it's checked

Checked against PySINDy 2.0.0: candidate terms and derivatives to 1e-12, fitted coefficients to 1e-9. The scripts in `reference/` reproduce the comparison; `page_check.py` tests the app's page on the site and needs the site's files, the rest run from this repository.

## Build

You need Rust (via [rustup](https://rustup.rs)) and the WebAssembly target:

```
rustup target add wasm32-unknown-unknown
cargo test --release
cargo build --release --target wasm32-unknown-unknown
```

The engine is then `target/wasm32-unknown-unknown/release/laws.wasm`, the file the page loads.

## Data

`data/lynx-hare.csv` is the Hudson's Bay Company lynx and hare series, by way of stan-dev/example-models (BSD-3-Clause); its source and licence are in [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).

## Licence

MIT, see [LICENSE](LICENSE). Parts are ported from PySINDy (MIT); their notices are in [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).

// Ported from PySINDy 2.0.0 (https://github.com/dynamicslab/pysindy), under its MIT licence:
//
// MIT License
//
// Copyright (c) for portions of project PySINDy are held by Markus Quade, 2019 as
// part of project sparsereg. All other copyright for project PySINDy are held by
// Brian de Silva and Kathleen Champion 2019.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Finite differences: PySINDy's `FiniteDifference(order=2)` for a first derivative.
//! Inside the series a 3-point central stencil; at each end a 3-point one-sided stencil over the
//! first (last) three points. Weights are the closed-form 3-point Lagrange derivative, which is
//! what PySINDy's `np.linalg.solve` stencil gives for uniform and non-uniform t alike.

/// Weights for d/dt at `at` from samples at t0, t1, t2.
fn lagrange3(t0: f64, t1: f64, t2: f64, at: f64) -> [f64; 3] {
    [
        ((at - t1) + (at - t2)) / ((t0 - t1) * (t0 - t2)),
        ((at - t0) + (at - t2)) / ((t1 - t0) * (t1 - t2)),
        ((at - t0) + (at - t1)) / ((t2 - t0) * (t2 - t1)),
    ]
}

/// du/dt for an n × d row-major series. Needs n >= 3.
pub fn finite_diff(t: &[f64], u: &[f64], n: usize, d: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * d];
    for i in 0..n {
        let c = if i == 0 { 1 } else if i == n - 1 { n - 2 } else { i };
        let w = lagrange3(t[c - 1], t[c], t[c + 1], t[i]);
        for j in 0..d {
            out[i * d + j] = w[0] * u[(c - 1) * d + j] + w[1] * u[c * d + j] + w[2] * u[(c + 1) * d + j];
        }
    }
    out
}

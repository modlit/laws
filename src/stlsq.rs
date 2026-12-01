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

//! STLSQ (sequentially thresholded least squares) with PySINDy 2.0 semantics
//! (`optimizers/stlsq.py`, `optimizers/base.py`): ridge solves on the current support, terms
//! with |c| >= threshold kept, a joint loop over all equations that stops when nothing changed,
//! then a plain least-squares refit ("unbias") on the final support. Worked from the Gram matrix.

use crate::linalg::{cholesky_solve, Gram};

pub const ALPHA: f64 = 0.05;
pub const MAX_ITER: usize = 20;

#[derive(Clone, Debug)]
pub struct Fit {
    /// d × k.
    pub coef: Vec<f64>,
    pub iters: usize,
    pub converged: bool,
    pub singular: bool,
}

pub fn stlsq(gram: &Gram, threshold: f64, alpha: f64, max_iter: usize) -> Fit {
    let (k, d) = (gram.k, gram.d);
    let mut ind = vec![true; d * k];
    let total = d * k;
    let mut coef = vec![0.0; d * k];
    let mut prev = vec![true; d * k];
    let (mut iters, mut converged, mut singular) = (0, false, false);
    for _ in 0..max_iter {
        if !ind.iter().any(|&v| v) {
            coef.iter_mut().for_each(|c| *c = 0.0);
            converged = true;
            break;
        }
        coef.iter_mut().for_each(|c| *c = 0.0);
        for e in 0..d {
            let idx: Vec<usize> = (0..k).filter(|&m| ind[e * k + m]).collect();
            if idx.is_empty() {
                continue;
            }
            let c = match cholesky_solve(&gram.sub(&idx, alpha), idx.len(), &gram.rhs(e, &idx)) {
                Some(c) => c,
                None => {
                    singular = true;
                    vec![0.0; idx.len()]
                }
            };
            iters += 1;
            for (a, &m) in idx.iter().enumerate() {
                let keep = c[a].abs() >= threshold;
                coef[e * k + m] = if keep { c[a] } else { 0.0 };
                ind[e * k + m] = keep;
            }
        }
        let now: Vec<bool> = coef.iter().map(|&c| c != 0.0).collect();
        let n_sel = ind.iter().filter(|&&v| v).count();
        if n_sel == total || now == prev {
            converged = true;
            break;
        }
        prev = now;
    }
    // Unbias: plain least squares on the final support.
    let mut out = vec![0.0; d * k];
    for e in 0..d {
        let idx: Vec<usize> = (0..k).filter(|&m| coef[e * k + m].abs() > 1e-14).collect();
        if idx.is_empty() {
            continue;
        }
        match cholesky_solve(&gram.sub(&idx, 0.0), idx.len(), &gram.rhs(e, &idx)) {
            Some(c) => {
                for (a, &m) in idx.iter().enumerate() {
                    out[e * k + m] = c[a];
                }
            }
            None => {
                singular = true;
                for &m in &idx {
                    out[e * k + m] = coef[e * k + m];
                }
            }
        }
    }
    Fit { coef: out, iters, converged, singular }
}

#[derive(Clone, Debug)]
pub struct Path {
    pub step: f64,
    pub thresholds: Vec<f64>,
    /// Per threshold, d × k.
    pub coef: Vec<Vec<f64>>,
}

pub const MAX_GRID: usize = 200;

/// The largest |coefficient| of the full-library ridge fit: above it everything is zero.
pub fn ridge_max(gram: &Gram) -> f64 {
    let idx: Vec<usize> = (0..gram.k).collect();
    let a = gram.sub(&idx, ALPHA);
    (0..gram.d)
        .filter_map(|e| cholesky_solve(&a, gram.k, &gram.rhs(e, &idx)))
        .flatten()
        .map(f64::abs)
        .fold(0.0, f64::max)
}

/// Step 1, 2 or 5 × 10^m: the smallest that keeps the grid at MAX_GRID points or fewer.
/// Returns (mantissa, exponent).
fn grid_step(top: f64) -> (u64, i32) {
    let mut m = (top / MAX_GRID as f64).log10().floor() as i32 - 1;
    loop {
        for mant in [1u64, 2, 5] {
            let step = mant as f64 * 10f64.powi(m);
            if (top / step).ceil() as usize <= MAX_GRID {
                return (mant, m);
            }
        }
        m += 1;
    }
}

fn grid_value(i: u64, mant: u64, m: i32) -> f64 {
    if m < 0 {
        (i * mant) as f64 / 10f64.powi(-m)
    } else {
        (i * mant) as f64 * 10f64.powi(m)
    }
}

pub fn threshold_path(gram: &Gram) -> Path {
    let top = ridge_max(gram).max(1e-12);
    let (mant, m) = grid_step(top);
    let step = grid_value(1, mant, m);
    let count = ((top / step).ceil() as u64).max(1);
    let thresholds: Vec<f64> = (1..=count).map(|i| grid_value(i, mant, m)).collect();
    let coef = thresholds.iter().map(|&t| stlsq(gram, t, ALPHA, MAX_ITER).coef).collect();
    Path { step, thresholds, coef }
}

#[derive(Clone, Debug)]
pub struct Band {
    pub lo: f64,
    pub hi: f64,
    /// d × k.
    pub support: Vec<bool>,
}

/// Runs of identical support along the path.
pub fn bands(path: &Path) -> Vec<Band> {
    let mut out: Vec<Band> = Vec::new();
    for (t, c) in path.thresholds.iter().zip(&path.coef) {
        let s: Vec<bool> = c.iter().map(|&v| v != 0.0).collect();
        match out.last_mut() {
            Some(b) if b.support == s => b.hi = *t,
            _ => out.push(Band { lo: *t, hi: *t, support: s }),
        }
    }
    out
}

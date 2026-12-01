//! Rival models (every 1- and 2-term model, ranked by R²) and leave-one-out counts.

use crate::linalg::{cholesky_solve, Gram};
use crate::stlsq::{stlsq, ALPHA, MAX_ITER};

#[derive(Clone, Debug)]
pub struct Rival {
    /// 1 or 2 term indices, in library order.
    pub terms: Vec<usize>,
    pub coef: Vec<f64>,
    pub r2: f64,
}

fn fit_subset(g: &Gram, eq: usize, idx: &[usize]) -> Option<(Vec<f64>, f64)> {
    let c = cholesky_solve(&g.sub(idx, 0.0), idx.len(), &g.rhs(eq, idx))?;
    let tss = g.tss(eq);
    let r2 = 1.0 - g.rss(eq, idx, &c) / tss;
    if r2.is_finite() { Some((c, r2)) } else { None }
}

/// All k + k(k−1)/2 subsets by plain least squares, best R² first (ties: fewer terms, then
/// library order). Singular subsets are skipped.
pub fn rivals(gram: &Gram, eq: usize) -> Vec<Rival> {
    let k = gram.k;
    let mut out = Vec::with_capacity(k + k * (k - 1) / 2);
    for i in 0..k {
        if let Some((c, r2)) = fit_subset(gram, eq, &[i]) {
            out.push(Rival { terms: vec![i], coef: c, r2 });
        }
    }
    for i in 0..k {
        for j in i + 1..k {
            if let Some((c, r2)) = fit_subset(gram, eq, &[i, j]) {
                out.push(Rival { terms: vec![i, j], coef: c, r2 });
            }
        }
    }
    out.sort_by(|a, b| {
        b.r2.partial_cmp(&a.r2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.terms.len().cmp(&b.terms.len()))
            .then(a.terms.cmp(&b.terms))
    });
    out
}

/// R² of a given coefficient row (the slider's model) for equation `eq`.
pub fn r2_of(gram: &Gram, eq: usize, coef_row: &[f64]) -> f64 {
    let idx: Vec<usize> = (0..gram.k).filter(|&m| coef_row[m] != 0.0).collect();
    let c: Vec<f64> = idx.iter().map(|&m| coef_row[m]).collect();
    1.0 - gram.rss(eq, &idx, &c) / gram.tss(eq)
}

/// The best 2-term model by R² (equivalently, by residual sum of squares).
pub fn best_pair(gram: &Gram, eq: usize) -> Option<Vec<usize>> {
    let mut best: Option<(f64, Vec<usize>)> = None;
    for i in 0..gram.k {
        for j in i + 1..gram.k {
            if let Some((_, r2)) = fit_subset(gram, eq, &[i, j]) {
                if best.as_ref().map_or(true, |b| r2 > b.0) {
                    best = Some((r2, vec![i, j]));
                }
            }
        }
    }
    best.map(|b| b.1)
}

pub struct Folds {
    pub ranges: Vec<std::ops::Range<usize>>,
}

pub const ROW_FOLDS_UP_TO: usize = 500;
pub const BLOCKS: usize = 50;

/// One row per fold up to 500 rows, otherwise 50 contiguous blocks.
pub fn folds(n: usize) -> Folds {
    if n <= ROW_FOLDS_UP_TO {
        return Folds { ranges: (0..n).map(|i| i..i + 1).collect() };
    }
    Folds { ranges: (0..BLOCKS).map(|b| b * n / BLOCKS..(b + 1) * n / BLOCKS).collect() }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Count {
    pub support: Vec<bool>,
    pub times: u32,
}

/// Per fold, the STLSQ support (d × k) with that fold left out.
pub fn loo_support_rows(theta: &[f64], dx: &[f64], gram: &Gram, folds: &Folds, threshold: f64) -> Vec<Vec<bool>> {
    folds
        .ranges
        .iter()
        .map(|r| {
            let g = gram.without(theta, dx, r.clone());
            stlsq(&g, threshold, ALPHA, MAX_ITER).coef.iter().map(|&c| c != 0.0).collect()
        })
        .collect()
}

fn tally<T: PartialEq + Clone>(items: impl Iterator<Item = T>) -> Vec<(T, u32)> {
    let mut out: Vec<(T, u32)> = Vec::new();
    for it in items {
        match out.iter_mut().find(|(s, _)| *s == it) {
            Some(e) => e.1 += 1,
            None => out.push((it, 1)),
        }
    }
    // Most frequent first; stable, so ties keep first-seen order.
    out.sort_by(|a, b| b.1.cmp(&a.1));
    out
}

/// Per equation, the support patterns seen across folds and how often, most frequent first.
pub fn loo_support(theta: &[f64], dx: &[f64], gram: &Gram, folds: &Folds, threshold: f64) -> Vec<Vec<Count>> {
    let rows = loo_support_rows(theta, dx, gram, folds, threshold);
    let k = gram.k;
    (0..gram.d)
        .map(|e| {
            tally(rows.iter().map(|r| r[e * k..e * k + k].to_vec()))
                .into_iter()
                .map(|(support, times)| Count { support, times })
                .collect()
        })
        .collect()
}

/// How often each 2-term model is the best one with a fold left out, most frequent first.
pub fn loo_top2(theta: &[f64], dx: &[f64], gram: &Gram, folds: &Folds, eq: usize) -> Vec<(Vec<usize>, u32)> {
    tally(folds.ranges.iter().filter_map(|r| best_pair(&gram.without(theta, dx, r.clone()), eq)))
}

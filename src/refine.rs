//! Trajectory refinement: a different fit from SINDy. Starting from SINDy's model, Levenberg–
//! Marquardt adjusts the nonzero coefficients and the initial state so the forward run matches
//! the data (log units when the data are positive). The model structure is kept as SINDy chose it.

use crate::data::{all_positive, scales, Data};
use crate::sim::{drift_from, guard_of, rk45, Drift, Model, RunEnd};

pub struct Refined {
    pub model: Model,
    pub x0: Vec<f64>,
    pub drift: Drift,
    pub evals: usize,
    pub ok: bool,
}

pub const MAX_EVALS: usize = 100;
const BAD: f64 = 10.0;

struct Problem<'a> {
    m: &'a Model,
    data: &'a Data,
    idx: Vec<usize>,
    log: bool,
    s: Vec<f64>,
    guard: Vec<f64>,
}

impl Problem<'_> {
    fn unpack(&self, q: &[f64]) -> (Model, Vec<f64>) {
        let mut m = self.m.clone();
        for (a, &i) in self.idx.iter().enumerate() {
            m.coef[i] = q[a];
        }
        let p = self.idx.len();
        let x0 = q[p..].iter().map(|&v| if self.log { v.exp() } else { v }).collect();
        (m, x0)
    }

    fn residuals(&self, q: &[f64]) -> Vec<f64> {
        let (n, d) = (self.data.n, self.data.d);
        let (m, x0) = self.unpack(q);
        let (sim, end) = rk45(&m, &x0, self.data.t[0], &self.data.t, 1e-10, 1e-10, &self.guard);
        let mut r = vec![BAD; n * d];
        if end != RunEnd::Done || sim.len() != n * d {
            return r;
        }
        for i in 0..n * d {
            let (a, b) = (sim[i], self.data.x[i]);
            r[i] = if self.log {
                if a > 0.0 { a.ln() - b.ln() } else { BAD }
            } else {
                (a - b) / self.s[i % d]
            };
        }
        r
    }
}

fn cost(r: &[f64]) -> f64 {
    r.iter().map(|v| v * v).sum::<f64>()
}

fn solve(a: &mut [f64], b: &mut [f64], p: usize) -> bool {
    for c in 0..p {
        let piv = (c..p).max_by(|&i, &j| a[i * p + c].abs().partial_cmp(&a[j * p + c].abs()).unwrap()).unwrap();
        if !(a[piv * p + c].abs() > 1e-300) {
            return false;
        }
        for j in 0..p {
            a.swap(c * p + j, piv * p + j);
        }
        b.swap(c, piv);
        for i in c + 1..p {
            let f = a[i * p + c] / a[c * p + c];
            for j in c..p {
                a[i * p + j] -= f * a[c * p + j];
            }
            b[i] -= f * b[c];
        }
    }
    for c in (0..p).rev() {
        let s: f64 = (c + 1..p).map(|j| a[c * p + j] * b[j]).sum();
        b[c] = (b[c] - s) / a[c * p + c];
    }
    b.iter().all(|v| v.is_finite())
}

pub fn refine(m: &Model, data: &Data) -> Refined {
    let d = data.d;
    let log = all_positive(&data.x);
    let idx: Vec<usize> = (0..m.coef.len()).filter(|&i| m.coef[i] != 0.0).collect();
    let pr = Problem { m, data, idx: idx.clone(), log, s: scales(&data.x, data.n, d), guard: guard_of(data) };
    let x0 = &data.x[..d];
    let mut q: Vec<f64> = idx.iter().map(|&i| m.coef[i]).collect();
    q.extend(x0.iter().map(|&v| if log { v.ln() } else { v }));
    let np = q.len();
    let mut r = pr.residuals(&q);
    let mut evals = 1;
    let start_cost = cost(&r);
    let mut c0 = start_cost;
    let mut lambda = 1e-3;
    let nr = r.len();
    'outer: while evals + np + 1 <= MAX_EVALS {
        // Forward-difference Jacobian, nr × np.
        let mut jac = vec![0.0; nr * np];
        for a in 0..np {
            let h = 1e-7 * q[a].abs().max(1e-3);
            let mut qa = q.clone();
            qa[a] += h;
            let ra = pr.residuals(&qa);
            evals += 1;
            for i in 0..nr {
                jac[i * np + a] = (ra[i] - r[i]) / h;
            }
        }
        let mut jtj = vec![0.0; np * np];
        let mut jtr = vec![0.0; np];
        for i in 0..nr {
            for a in 0..np {
                jtr[a] += jac[i * np + a] * r[i];
                for b in 0..np {
                    jtj[a * np + b] += jac[i * np + a] * jac[i * np + b];
                }
            }
        }
        loop {
            if evals >= MAX_EVALS {
                break 'outer;
            }
            let mut a = jtj.clone();
            for k in 0..np {
                a[k * np + k] += lambda * jtj[k * np + k].max(1e-12);
            }
            let mut step: Vec<f64> = jtr.iter().map(|v| -v).collect();
            if !solve(&mut a, &mut step, np) {
                lambda *= 10.0;
                continue;
            }
            let qn: Vec<f64> = q.iter().zip(&step).map(|(a, b)| a + b).collect();
            let rn = pr.residuals(&qn);
            evals += 1;
            let cn = cost(&rn);
            if cn < c0 {
                let rel = (c0 - cn) / c0.max(1e-300);
                q = qn;
                r = rn;
                c0 = cn;
                lambda = (lambda / 10.0).max(1e-12);
                if rel < 1e-10 {
                    break 'outer;
                }
                break;
            }
            lambda *= 10.0;
            if lambda > 1e10 {
                break 'outer;
            }
        }
    }
    let (model, x0r) = pr.unpack(&q);
    let drift = drift_from(&model, data, &x0r);
    let ok = c0 < start_cost && drift.end == RunEnd::Done;
    Refined { model, x0: x0r, drift, evals, ok }
}

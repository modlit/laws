//! The discovered model run forward: Dormand–Prince RK45, the drift report (period, error) and
//! the model's equilibrium.

use crate::data::{all_positive, scales, Data};
use crate::library::Library;

#[derive(Clone, Debug)]
pub struct Model {
    pub lib: Library,
    /// d × k, scaled units.
    pub coef: Vec<f64>,
    pub s: Vec<f64>,
}

impl Model {
    /// dx_i/dt = s_i · Σ c_ik θ_k(x/s, x), in raw units.
    pub fn rhs(&self, x: &[f64], out: &mut [f64]) {
        let (d, k) = (self.lib.d, self.lib.len());
        let u: Vec<f64> = (0..d).map(|j| x[j] / self.s[j]).collect();
        let mut th = vec![0.0; k];
        self.lib.eval(&u, x, &mut th);
        for i in 0..d {
            out[i] = self.s[i] * (0..k).map(|m| self.coef[i * k + m] * th[m]).sum::<f64>();
        }
    }

    /// Central differences with a relative step of 1e-6. d × d, row-major (∂f_i/∂x_j at [i*d+j]).
    pub fn jacobian(&self, x: &[f64]) -> Vec<f64> {
        let d = self.lib.d;
        let mut jac = vec![0.0; d * d];
        let (mut fp, mut fm) = (vec![0.0; d], vec![0.0; d]);
        for j in 0..d {
            let h = 1e-6 * x[j].abs().max(self.s[j]);
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[j] += h;
            xm[j] -= h;
            self.rhs(&xp, &mut fp);
            self.rhs(&xm, &mut fm);
            for i in 0..d {
                jac[i * d + j] = (fp[i] - fm[i]) / (2.0 * h);
            }
        }
        jac
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum RunEnd {
    Done,
    /// A value left the guard or went non-finite.
    BlowUp { t: f64 },
    /// The solver gave up: the step collapsed or the step limit was reached.
    Stall { t: f64 },
}

const A: [[f64; 6]; 6] = [
    [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
    [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0],
    [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0],
    [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
];
/// 5th-order weights minus the embedded 4th-order ones.
const E: [f64; 7] = [
    35.0 / 384.0 - 5179.0 / 57600.0,
    0.0,
    500.0 / 1113.0 - 7571.0 / 16695.0,
    125.0 / 192.0 - 393.0 / 640.0,
    -2187.0 / 6784.0 + 92097.0 / 339200.0,
    11.0 / 84.0 - 187.0 / 2100.0,
    -1.0 / 40.0,
];
const MAX_STEPS: usize = 400_000;

/// Dormand–Prince with adaptive steps; outputs at `t_eval` by cubic Hermite interpolation.
/// Stops with `BlowUp` when any |x_j| exceeds `guard[j]` or a value is non-finite, and with
/// `Stall` when the step collapses or the step limit is reached; the output then holds only the
/// `t_eval` points reached (n_reached × d).
pub fn rk45(m: &Model, x0: &[f64], t0: f64, t_eval: &[f64], rtol: f64, atol: f64, guard: &[f64]) -> (Vec<f64>, RunEnd) {
    let d = x0.len();
    let mut out = Vec::with_capacity(t_eval.len() * d);
    let mut next = 0;
    while next < t_eval.len() && t_eval[next] <= t0 {
        out.extend_from_slice(x0);
        next += 1;
    }
    let t_end = match t_eval.last() {
        Some(&t) if t > t0 => t,
        _ => return (out, RunEnd::Done),
    };
    let mut t = t0;
    let mut y = x0.to_vec();
    let mut f = vec![0.0; d];
    m.rhs(&y, &mut f);
    let mut h = 0.01 * (t_end - t0);
    let mut k = vec![vec![0.0; d]; 7];
    let mut ytmp = vec![0.0; d];
    let mut steps = 0;
    while next < t_eval.len() {
        steps += 1;
        if steps > MAX_STEPS || h < 1e-12 * (t.abs() + 1.0) {
            return (out, RunEnd::Stall { t });
        }
        h = h.min(t_end - t);
        k[0].copy_from_slice(&f);
        for s in 0..6 {
            for j in 0..d {
                ytmp[j] = y[j] + h * (0..=s).map(|r| A[s][r] * k[r][j]).sum::<f64>();
            }
            m.rhs(&ytmp, &mut k[s + 1]);
        }
        // ytmp is now the 5th-order solution (row 6 of A), k[6] its derivative (FSAL).
        let mut err = 0.0;
        for j in 0..d {
            let e = h * (0..7).map(|r| E[r] * k[r][j]).sum::<f64>();
            let sc = atol + rtol * y[j].abs().max(ytmp[j].abs());
            err += (e / sc) * (e / sc);
        }
        err = (err / d as f64).sqrt();
        if !err.is_finite() {
            h *= 0.2;
            continue;
        }
        if err <= 1.0 {
            let t1 = t + h;
            while next < t_eval.len() && t_eval[next] <= t1 + 1e-12 * t1.abs().max(1.0) {
                let th = ((t_eval[next] - t) / h).clamp(0.0, 1.0);
                let (h00, h10, h01, h11) = (
                    2.0 * th.powi(3) - 3.0 * th * th + 1.0,
                    th.powi(3) - 2.0 * th * th + th,
                    -2.0 * th.powi(3) + 3.0 * th * th,
                    th.powi(3) - th * th,
                );
                for j in 0..d {
                    out.push(h00 * y[j] + h10 * h * f[j] + h01 * ytmp[j] + h11 * h * k[6][j]);
                }
                next += 1;
            }
            t = t1;
            y.copy_from_slice(&ytmp);
            f.copy_from_slice(&k[6]);
            if y.iter().zip(guard).any(|(v, g)| !v.is_finite() || v.abs() > *g) {
                // Drop interpolated points from a step that left the guard.
                return (out, RunEnd::BlowUp { t });
            }
            if t >= t_end {
                break;
            }
        }
        let fac = if err == 0.0 { 5.0 } else { (0.9 * err.powf(-0.2)).clamp(0.2, 5.0) };
        h *= fac;
    }
    (out, RunEnd::Done)
}

/// The time of the largest sample in each excursion above the series mean. Excursions whose
/// maximum sits at either end of the series are not peaks. With `refine`, the time is refined by
/// a parabola through the three samples around the maximum (for a dense model run).
pub fn peaks(t: &[f64], y: &[f64], refine: bool) -> Vec<f64> {
    let n = y.len();
    if n < 3 {
        return Vec::new();
    }
    let mean = y.iter().sum::<f64>() / n as f64;
    let (lo, hi) = y.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let min_rise = 1e-3 * (hi - lo);
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if y[i] > mean {
            let mut best = i;
            while i < n && y[i] > mean {
                if y[i] > y[best] {
                    best = i;
                }
                i += 1;
            }
            if best == 0 || best == n - 1 || y[best] - mean < min_rise || !(hi > lo) {
                continue;
            }
            let mut tp = t[best];
            if refine {
                let (a, b, c) = (y[best - 1], y[best], y[best + 1]);
                let den = a - 2.0 * b + c;
                if den < 0.0 {
                    let off = 0.5 * (a - c) / den;
                    tp += off * (t[best + 1] - t[best - 1]) / 2.0;
                }
            }
            out.push(tp);
        } else {
            i += 1;
        }
    }
    out
}

/// Mean spacing of the peaks; `None` with fewer than 3.
pub fn period(peak_times: &[f64]) -> Option<f64> {
    if peak_times.len() < 3 {
        return None;
    }
    Some((peak_times[peak_times.len() - 1] - peak_times[0]) / (peak_times.len() - 1) as f64)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ErrKind {
    LogRms,
    RelRms,
}

/// Per column: log-RMS when every value (data and model) is positive, otherwise RMS divided by
/// the column's mean |value|. Over the rows the run reached (`sim` may be shorter than `data`).
pub fn errors(sim: &[f64], data: &[f64], n: usize, d: usize, s: &[f64]) -> (Vec<f64>, ErrKind) {
    let m = (sim.len() / d).min(n);
    if m == 0 {
        return (vec![f64::NAN; d], if all_positive(data) { ErrKind::LogRms } else { ErrKind::RelRms });
    }
    let kind = if all_positive(&data[..n * d]) && all_positive(&sim[..m * d]) { ErrKind::LogRms } else { ErrKind::RelRms };
    let err = (0..d)
        .map(|j| {
            let ss: f64 = (0..m)
                .map(|i| {
                    let (a, b) = (sim[i * d + j], data[i * d + j]);
                    let r = if kind == ErrKind::LogRms { a.ln() - b.ln() } else { (a - b) / s[j] };
                    r * r
                })
                .sum();
            (ss / m as f64).sqrt()
        })
        .collect();
    (err, kind)
}

fn solve_small(a: &mut [f64], b: &mut [f64], d: usize) -> bool {
    // Gaussian elimination with partial pivoting; a is d × d.
    for c in 0..d {
        let p = (c..d).max_by(|&i, &j| a[i * d + c].abs().partial_cmp(&a[j * d + c].abs()).unwrap()).unwrap();
        if a[p * d + c].abs() < 1e-300 || !a[p * d + c].is_finite() {
            return false;
        }
        for j in 0..d {
            a.swap(c * d + j, p * d + j);
        }
        b.swap(c, p);
        for i in c + 1..d {
            let f = a[i * d + c] / a[c * d + c];
            for j in c..d {
                a[i * d + j] -= f * a[c * d + j];
            }
            b[i] -= f * b[c];
        }
    }
    for c in (0..d).rev() {
        let s: f64 = (c + 1..d).map(|j| a[c * d + j] * b[j]).sum();
        b[c] = (b[c] - s) / a[c * d + c];
    }
    true
}

/// Newton's method on the fitted vector field from `start`. `None` unless it converges
/// (|f| < 1e-10 · max s) inside [lo, hi] in every column.
pub fn equilibrium(m: &Model, start: &[f64], lo: &[f64], hi: &[f64]) -> Option<Vec<f64>> {
    let d = start.len();
    let tol = 1e-10 * m.s.iter().cloned().fold(0.0, f64::max);
    let mut x = start.to_vec();
    let mut f = vec![0.0; d];
    for _ in 0..50 {
        m.rhs(&x, &mut f);
        if !f.iter().all(|v| v.is_finite()) {
            return None;
        }
        if f.iter().all(|v| v.abs() < tol) {
            let inside = (0..d).all(|j| x[j] >= lo[j] && x[j] <= hi[j]);
            return if inside { Some(x) } else { None };
        }
        let mut jac = m.jacobian(&x);
        let mut step = f.clone();
        if !solve_small(&mut jac, &mut step, d) {
            return None;
        }
        for j in 0..d {
            x[j] -= step[j];
        }
    }
    None
}

#[derive(Clone, Debug)]
pub struct Drift {
    /// At the data times, n_reached × d.
    pub sim: Vec<f64>,
    pub end: RunEnd,
    /// How the 10× run (used for the period) ended.
    pub long_end: RunEnd,
    pub model_period: Option<f64>,
    /// The long run's peaks of the first state (times).
    pub model_peaks: Vec<f64>,
    pub data_peaks: Vec<Vec<f64>>,
    pub err: Vec<f64>,
    pub err_kind: ErrKind,
    pub eq: Option<Vec<f64>>,
    pub means: Vec<f64>,
    pub x0: Vec<f64>,
}

pub fn guard_of(data: &Data) -> Vec<f64> {
    (0..data.d).map(|j| 10.0 * (0..data.n).map(|i| data.x[i * data.d + j].abs()).fold(0.0, f64::max)).collect()
}

pub fn drift(m: &Model, data: &Data) -> Drift {
    drift_from(m, data, &data.x[..data.d])
}

pub fn drift_from(m: &Model, data: &Data, x0: &[f64]) -> Drift {
    let (n, d) = (data.n, data.d);
    let guard = guard_of(data);
    let t0 = data.t[0];
    let (sim, end) = rk45(m, x0, t0, &data.t, 1e-9, 1e-9, &guard);
    let span = data.t[n - 1] - t0;
    let dt = span / 2000.0;
    let tl: Vec<f64> = (0..=20000).map(|i| t0 + i as f64 * dt).collect();
    let (long, long_end) = rk45(m, x0, t0, &tl, 1e-9, 1e-9, &guard);
    let y0: Vec<f64> = long.chunks(d).map(|r| r[0]).collect();
    let model_peaks = peaks(&tl[..y0.len()], &y0, true);
    // A run that ends early has no cycle to report: peaks before a runaway are not a period.
    let model_period = if long_end == RunEnd::Done { period(&model_peaks) } else { None };
    let data_peaks = (0..d)
        .map(|j| peaks(&data.t, &(0..n).map(|i| data.x[i * d + j]).collect::<Vec<_>>(), false))
        .collect();
    let s = scales(&data.x, n, d);
    let (err, err_kind) = errors(&sim, &data.x, n, d, &s);
    let means: Vec<f64> = (0..d).map(|j| (0..n).map(|i| data.x[i * d + j]).sum::<f64>() / n as f64).collect();
    let lo: Vec<f64> = (0..d).map(|j| (0..n).map(|i| data.x[i * d + j]).fold(f64::INFINITY, f64::min)).collect();
    let hi: Vec<f64> = (0..d).map(|j| (0..n).map(|i| data.x[i * d + j]).fold(f64::NEG_INFINITY, f64::max)).collect();
    let eq = equilibrium(m, &means, &lo, &hi);
    Drift { sim, end, long_end, model_period, model_peaks, data_peaks, err, err_kind, eq, means, x0: x0.to_vec() }
}

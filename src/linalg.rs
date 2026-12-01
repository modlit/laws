//! Small dense linear algebra: Cholesky solves and the Gram matrix of a library.

/// Solves A x = b for a symmetric k × k matrix. `None` if A is not (numerically) positive definite:
/// a pivot at or below 1e-13 of the largest diagonal entry counts as singular.
pub fn cholesky_solve(a: &[f64], k: usize, b: &[f64]) -> Option<Vec<f64>> {
    let dmax = (0..k).map(|i| a[i * k + i].abs()).fold(0.0, f64::max);
    if k == 0 {
        return Some(Vec::new());
    }
    if !(dmax > 0.0) || !dmax.is_finite() {
        return None;
    }
    let tol = 1e-13 * dmax;
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut s = a[i * k + j];
            for m in 0..j {
                s -= l[i * k + m] * l[j * k + m];
            }
            if i == j {
                if !(s > tol) {
                    return None;
                }
                l[i * k + i] = s.sqrt();
            } else {
                l[i * k + j] = s / l[j * k + j];
            }
        }
    }
    let mut y = vec![0.0; k];
    for i in 0..k {
        let mut s = b[i];
        for m in 0..i {
            s -= l[i * k + m] * y[m];
        }
        y[i] = s / l[i * k + i];
    }
    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let mut s = y[i];
        for m in i + 1..k {
            s -= l[m * k + i] * x[m];
        }
        x[i] = s / l[i * k + i];
    }
    Some(x)
}

/// Sufficient statistics of a library Θ (n × k) against derivatives (n × d).
#[derive(Clone, Debug)]
pub struct Gram {
    pub n: usize,
    pub k: usize,
    pub d: usize,
    /// ΘᵀΘ, k × k.
    pub g: Vec<f64>,
    /// Θᵀy per equation, d × k.
    pub b: Vec<f64>,
    /// Σ y² per equation.
    pub yy: Vec<f64>,
    /// Σ y per equation.
    pub ysum: Vec<f64>,
}

impl Gram {
    pub fn new(theta: &[f64], dx: &[f64], n: usize, k: usize, d: usize) -> Self {
        let mut gr = Gram { n: 0, k, d, g: vec![0.0; k * k], b: vec![0.0; d * k], yy: vec![0.0; d], ysum: vec![0.0; d] };
        gr.add(theta, dx, 0..n, 1.0);
        gr
    }

    fn add(&mut self, theta: &[f64], dx: &[f64], rows: std::ops::Range<usize>, sign: f64) {
        let (k, d) = (self.k, self.d);
        for i in rows {
            let r = &theta[i * k..i * k + k];
            let y = &dx[i * d..i * d + d];
            for a in 0..k {
                let ra = sign * r[a];
                if ra == 0.0 {
                    continue;
                }
                for c in a..k {
                    self.g[a * k + c] += ra * r[c];
                }
                for e in 0..d {
                    self.b[e * k + a] += ra * y[e];
                }
            }
            for e in 0..d {
                self.yy[e] += sign * y[e] * y[e];
                self.ysum[e] += sign * y[e];
            }
            if sign > 0.0 { self.n += 1 } else { self.n -= 1 }
        }
        for a in 0..k {
            for c in 0..a {
                self.g[a * k + c] = self.g[c * k + a];
            }
        }
    }

    /// The Gram matrix with some rows taken out (by subtracting their outer products).
    pub fn without(&self, theta: &[f64], dx: &[f64], rows: std::ops::Range<usize>) -> Gram {
        let mut g = self.clone();
        g.add(theta, dx, rows, -1.0);
        g
    }

    /// G restricted to the listed terms, plus `ridge` on the diagonal.
    pub fn sub(&self, idx: &[usize], ridge: f64) -> Vec<f64> {
        let m = idx.len();
        let mut s = vec![0.0; m * m];
        for (a, &i) in idx.iter().enumerate() {
            for (c, &j) in idx.iter().enumerate() {
                s[a * m + c] = self.g[i * self.k + j];
            }
            s[a * m + a] += ridge;
        }
        s
    }

    pub fn rhs(&self, eq: usize, idx: &[usize]) -> Vec<f64> {
        idx.iter().map(|&i| self.b[eq * self.k + i]).collect()
    }

    /// Residual sum of squares of coefficients `c` on terms `idx` for equation `eq`.
    pub fn rss(&self, eq: usize, idx: &[usize], c: &[f64]) -> f64 {
        let k = self.k;
        let mut q = 0.0;
        for (a, &i) in idx.iter().enumerate() {
            for (bb, &j) in idx.iter().enumerate() {
                q += c[a] * c[bb] * self.g[i * k + j];
            }
        }
        let lin: f64 = idx.iter().zip(c).map(|(&i, ci)| ci * self.b[eq * k + i]).sum();
        self.yy[eq] - 2.0 * lin + q
    }

    pub fn tss(&self, eq: usize) -> f64 {
        self.yy[eq] - self.ysum[eq] * self.ysum[eq] / self.n as f64
    }
}

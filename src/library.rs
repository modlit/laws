//! The candidate terms: PySINDy's `PolynomialLibrary(degree)` (bias first, then each degree in
//! `combinations_with_replacement` order), optionally followed by `FourierLibrary(n_frequencies=1)`
//! terms `sin(x), cos(x), sin(y), cos(y), ...` built from the raw (unscaled) columns.

#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    /// Exponent per state.
    Poly(Vec<u8>),
    Sin(usize),
    Cos(usize),
}

#[derive(Clone, Debug)]
pub struct Library {
    pub d: usize,
    pub degree: u32,
    pub trig: bool,
    pub terms: Vec<Term>,
}

fn combos(d: usize, deg: usize, start: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<u8>>) {
    if cur.len() == deg {
        let mut e = vec![0u8; d];
        for &j in cur.iter() {
            e[j] += 1;
        }
        out.push(e);
        return;
    }
    for j in start..d {
        cur.push(j);
        combos(d, deg, j, cur, out);
        cur.pop();
    }
}

impl Library {
    pub fn new(d: usize, degree: u32, trig: bool) -> Self {
        let mut exps = vec![vec![0u8; d]];
        for deg in 1..=degree as usize {
            combos(d, deg, 0, &mut Vec::new(), &mut exps);
        }
        let mut terms: Vec<Term> = exps.into_iter().map(Term::Poly).collect();
        if trig {
            for j in 0..d {
                terms.push(Term::Sin(j));
                terms.push(Term::Cos(j));
            }
        }
        Library { d, degree, trig, terms }
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn names(&self, sym: &[&str]) -> Vec<String> {
        self.terms
            .iter()
            .map(|t| match t {
                Term::Poly(e) => {
                    let parts: Vec<String> = e
                        .iter()
                        .enumerate()
                        .filter(|(_, &p)| p > 0)
                        .map(|(j, &p)| if p == 1 { sym[j].to_string() } else { format!("{}^{}", sym[j], p) })
                        .collect();
                    if parts.is_empty() { "1".into() } else { parts.join(" ") }
                }
                Term::Sin(j) => format!("sin({})", sym[*j]),
                Term::Cos(j) => format!("cos({})", sym[*j]),
            })
            .collect()
    }

    /// One row: `u` scaled, `x_raw` raw.
    pub fn eval(&self, u: &[f64], x_raw: &[f64], out: &mut [f64]) {
        for (k, t) in self.terms.iter().enumerate() {
            out[k] = match t {
                Term::Poly(e) => {
                    let mut v = 1.0;
                    for (j, &p) in e.iter().enumerate() {
                        for _ in 0..p {
                            v *= u[j];
                        }
                    }
                    v
                }
                Term::Sin(j) => x_raw[*j].sin(),
                Term::Cos(j) => x_raw[*j].cos(),
            };
        }
    }

    /// n × k, row-major.
    pub fn build(&self, u: &[f64], x_raw: &[f64], n: usize) -> Vec<f64> {
        let (d, k) = (self.d, self.len());
        let mut out = vec![0.0; n * k];
        for i in 0..n {
            self.eval(&u[i * d..i * d + d], &x_raw[i * d..i * d + d], &mut out[i * k..i * k + k]);
        }
        out
    }
}

/// Coefficients in raw units: for Π u_j^p_j in equation i, s_i · c / Π s_j^p_j; for sin/cos, s_i · c.
pub fn raw_coefficients(lib: &Library, coef: &[f64], s: &[f64]) -> Vec<f64> {
    let k = lib.len();
    let mut out = vec![0.0; lib.d * k];
    for i in 0..lib.d {
        for (m, t) in lib.terms.iter().enumerate() {
            let c = coef[i * k + m];
            out[i * k + m] = match t {
                Term::Poly(e) => s[i] * c / e.iter().enumerate().map(|(j, &p)| s[j].powi(p as i32)).product::<f64>(),
                _ => s[i] * c,
            };
        }
    }
    out
}

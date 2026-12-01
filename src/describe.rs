//! A plain-language reading of each fitted equation, term by term.

use crate::library::{Library, Term};

/// Two significant figures, without trailing zeros past them.
pub fn sig2(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let mag = v.abs().log10().floor() as i32;
    let dec = (1 - mag).max(0) as usize;
    format!("{:.*}", dec, v)
}

/// One sentence per equation, using raw-unit coefficients (d × k).
pub fn describe(lib: &Library, raw: &[f64], names: &[&str], time_unit: &str) -> Vec<String> {
    let (d, k) = (lib.d, lib.len());
    let term_names = lib.names(names);
    (0..d)
        .map(|i| {
            let me = names[i];
            let mut parts = Vec::new();
            for (m, t) in lib.terms.iter().enumerate() {
                let c = raw[i * k + m];
                if c == 0.0 {
                    continue;
                }
                let part = match t {
                    Term::Poly(e) => {
                        let nz: Vec<(usize, u8)> = e.iter().enumerate().filter(|(_, &p)| p > 0).map(|(j, &p)| (j, p)).collect();
                        match nz.as_slice() {
                            [] => format!("a steady {} of {}", if c > 0.0 { "inflow" } else { "outflow" }, sig2(c.abs())),
                            [(j, 1)] if *j == i => {
                                if c > 0.0 {
                                    format!("{me} grows by itself at {} per {time_unit}", sig2(c))
                                } else {
                                    format!("{me} declines by itself at {} per {time_unit}", sig2(c.abs()))
                                }
                            }
                            [(a, 1), (b, 1)] if *a == i || *b == i => {
                                let other = if *a == i { *b } else { *a };
                                format!(
                                    "{me} {} in proportion to {me} × {}",
                                    if c > 0.0 { "rises" } else { "falls" },
                                    names[other]
                                )
                            }
                            [(j, 2)] if *j == i && c < 0.0 => format!("{me} limits itself (crowding)"),
                            _ => format!("other term: {} {}", sig2(c), term_names[m]),
                        }
                    }
                    _ => format!("other term: {} {}", sig2(c), term_names[m]),
                };
                parts.push(part);
            }
            if parts.is_empty() {
                format!("no terms survive: {me} looks constant at this threshold")
            } else {
                let mut s = parts.join("; ");
                if let Some(f) = s.get(..1) {
                    s = f.to_uppercase() + &s[1..];
                }
                s + "."
            }
        })
        .collect()
}

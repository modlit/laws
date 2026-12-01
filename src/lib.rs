//! laws: SINDy (sparse identification of nonlinear dynamics) for a pasted time series,
//! following PySINDy 2.0.0, with the views that say how far to trust the result: the threshold
//! path, rival models, leave-one-out counts and a forward run with its drift stated.
//!
//! The page talks to one static `State` through the exported functions at the bottom. Each call
//! leaves a JSON result in the output buffer.
pub mod data;
pub mod deriv;
pub mod describe;
pub mod json;
pub mod library;
pub mod linalg;
pub mod refine;
pub mod rivals;
pub mod sim;
pub mod stlsq;

#[cfg(test)]
mod testdata;
#[cfg(test)]
mod tests;

use data::{parse_csv, scales, time_unit, Data};
use deriv::finite_diff;
use describe::describe;
use json::Json;
use library::{raw_coefficients, Library, Term};
use linalg::Gram;
use rivals::{folds, loo_support, loo_top2, r2_of, rivals, Folds, Rival, ROW_FOLDS_UP_TO};
use sim::{Drift, ErrKind, Model, RunEnd};
use stlsq::{bands, threshold_path, Band, Path};

pub const TOP_RIVALS: usize = 10;
pub const DEFAULT_THRESHOLD: f64 = 0.2;
pub const LINE_POINTS: usize = 400;

pub struct Analysis {
    pub lib: Library,
    pub s: Vec<f64>,
    pub theta: Vec<f64>,
    pub dx: Vec<f64>,
    pub gram: Gram,
    pub path: Path,
    pub bands: Vec<Band>,
    pub rivals: Vec<Vec<Rival>>,
    pub folds: Folds,
    pub selected: Option<usize>,
}

#[derive(Default)]
pub struct State {
    pub input: Vec<u8>,
    pub data: Option<Data>,
    pub sym: Vec<String>,
    pub an: Option<Analysis>,
    pub out: String,
}

/// Short symbols for the columns: the first letter of each name, upper case, made unique.
pub fn symbols(names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (i, n) in names.iter().enumerate() {
        let letters: Vec<char> = n.chars().filter(|c| c.is_alphanumeric()).collect();
        let mut sym = letters.first().map(|c| c.to_uppercase().to_string()).unwrap_or_else(|| ["X", "Y", "Z"][i].to_string());
        let mut extra = 1;
        while out.contains(&sym) {
            sym = if extra < letters.len() {
                letters[..=extra].iter().collect::<String>().to_uppercase()
            } else {
                format!("{}{}", sym, i + 1)
            };
            extra += 1;
        }
        out.push(sym);
    }
    out
}

/// "dH/dt = 0.486 H − 0.0221 H L", with 3 significant figures.
pub fn equation(lhs: &str, coefs: &[f64], names: &[String]) -> String {
    let mut s = format!("d{lhs}/dt =");
    let mut any = false;
    for (c, n) in coefs.iter().zip(names) {
        if *c == 0.0 {
            continue;
        }
        let v = sig3(c.abs());
        let term = if n == "1" { v } else { format!("{v} {n}") };
        if !any {
            s += &format!(" {}{}", if *c < 0.0 { "−" } else { "" }, term);
        } else {
            s += &format!(" {} {}", if *c < 0.0 { "−" } else { "+" }, term);
        }
        any = true;
    }
    if !any {
        s += " 0 (no terms)";
    }
    s
}

pub fn sig3(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let mag = v.abs().log10().floor() as i32;
    if !(-4..6).contains(&mag) {
        return format!("{v:.2e}");
    }
    format!("{:.*}", (2 - mag).max(0) as usize, v)
}

fn raw_rival_coef(lib: &Library, eq: usize, terms: &[usize], coef: &[f64], s: &[f64]) -> Vec<f64> {
    terms
        .iter()
        .zip(coef)
        .map(|(&m, &c)| match &lib.terms[m] {
            Term::Poly(e) => s[eq] * c / e.iter().enumerate().map(|(j, &p)| s[j].powi(p as i32)).product::<f64>(),
            _ => s[eq] * c,
        })
        .collect()
}

impl State {
    pub fn load(&mut self, text: &str) -> bool {
        self.an = None;
        let mut j = Json::new();
        j.begin_obj();
        match parse_csv(text) {
            Ok(d) => {
                self.sym = symbols(&d.names);
                j.key("names").strs(&d.names);
                j.key("symbols").strs(&self.sym);
                j.key("time_name").str(&d.time_name);
                j.key("n").int(d.n as i64);
                j.key("d").int(d.d as i64);
                j.key("notes").strs(&d.notes);
                j.key("t").nums(&d.t);
                j.key("x").nums(&d.x);
                self.data = Some(d);
                j.end_obj();
                self.out = j.s;
                true
            }
            Err(e) => {
                self.data = None;
                j.key("error").str(&e);
                j.end_obj();
                self.out = j.s;
                false
            }
        }
    }

    fn fail(&mut self, msg: &str) -> u32 {
        let mut j = Json::new();
        j.begin_obj().key("error").str(msg).end_obj();
        self.out = j.s;
        1
    }

    pub fn analyse(&mut self, degree: u32, trig: bool) -> u32 {
        let Some(d) = self.data.as_ref() else { return self.fail("load data first") };
        let (n, dd) = (d.n, d.d);
        let lib = Library::new(dd, degree.clamp(1, 3), trig);
        let s = scales(&d.x, n, dd);
        let u: Vec<f64> = d.x.iter().enumerate().map(|(i, v)| v / s[i % dd]).collect();
        let theta = lib.build(&u, &d.x, n);
        let dx = finite_diff(&d.t, &u, n, dd);
        let gram = Gram::new(&theta, &dx, n, lib.len(), dd);
        if (0..dd).any(|e| !(gram.tss(e) > 0.0)) {
            return self.fail("a column never changes, so there is nothing to explain");
        }
        let path = threshold_path(&gram);
        let bands = bands(&path);
        let rv: Vec<Vec<Rival>> = (0..dd).map(|e| rivals(&gram, e)).collect();
        let f = folds(n);
        let default_index = path
            .thresholds
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - DEFAULT_THRESHOLD).abs().partial_cmp(&(b.1 - DEFAULT_THRESHOLD).abs()).unwrap())
            .map(|x| x.0)
            .unwrap_or(0);
        let names = lib.names(&self.sym.iter().map(|s| s.as_str()).collect::<Vec<_>>());
        let k = lib.len();
        let mut j = Json::new();
        j.begin_obj();
        j.key("terms").strs(&names);
        j.key("step").num(path.step);
        j.key("thresholds").nums(&path.thresholds);
        j.key("path").begin_arr();
        for c in &path.coef {
            j.begin_arr();
            for e in 0..dd {
                j.nums(&c[e * k..e * k + k]);
            }
            j.end_arr();
        }
        j.end_arr();
        j.key("bands").begin_arr();
        for b in &bands {
            j.begin_obj().key("lo").num(b.lo).key("hi").num(b.hi).key("support").begin_arr();
            for e in 0..dd {
                let t: Vec<usize> = (0..k).filter(|&m| b.support[e * k + m]).collect();
                j.ints(&t);
            }
            j.end_arr().end_obj();
        }
        j.end_arr();
        j.key("rivals").begin_arr();
        for (e, r) in rv.iter().enumerate() {
            j.begin_arr();
            for x in r.iter().take(TOP_RIVALS) {
                j.begin_obj();
                j.key("terms").ints(&x.terms);
                j.key("coef").nums(&raw_rival_coef(&lib, e, &x.terms, &x.coef, &s));
                j.key("r2").num(x.r2);
                j.end_obj();
            }
            j.end_arr();
        }
        j.end_arr();
        j.key("folds").int(f.ranges.len() as i64);
        j.key("default_index").int(default_index as i64);
        j.end_obj();
        self.out = j.s;
        self.an = Some(Analysis { lib, s, theta, dx, gram, path, bands, rivals: rv, folds: f, selected: None });
        0
    }

    fn model_at(&self, idx: usize) -> Option<Model> {
        let a = self.an.as_ref()?;
        Some(Model { lib: a.lib.clone(), coef: a.path.coef.get(idx)?.clone(), s: a.s.clone() })
    }

    /// "done", "blowup" or "stall", with the time the run stopped.
    fn write_end(j: &mut Json, key: &str, tkey: &str, end: &RunEnd) {
        let (kind, t) = match *end {
            RunEnd::Done => ("done", None),
            RunEnd::BlowUp { t } => ("blowup", Some(t)),
            RunEnd::Stall { t } => ("stall", Some(t)),
        };
        j.key(key).str(kind);
        if let Some(t) = t {
            j.key(tkey).num(t);
        }
    }

    fn write_drift(j: &mut Json, m: &Model, dr: &Drift, data: &Data) {
        let d = data.d;
        j.key("drift").begin_obj();
        j.key("t").nums(&data.t[..dr.sim.len() / d]);
        j.key("sim").nums(&dr.sim);
        // A finer line over the data span, for drawing.
        let (t0, t1) = (data.t[0], data.t[data.n - 1]);
        let lt: Vec<f64> = (0..LINE_POINTS).map(|i| t0 + (t1 - t0) * i as f64 / (LINE_POINTS - 1) as f64).collect();
        let (line, _) = sim::rk45(m, &dr.x0, t0, &lt, 1e-9, 1e-9, &sim::guard_of(data));
        j.key("line_t").nums(&lt[..line.len() / d]);
        j.key("line").nums(&line);
        Self::write_end(j, "end", "end_t", &dr.end);
        Self::write_end(j, "long_end", "long_end_t", &dr.long_end);
        j.key("period").opt_num(dr.model_period);
        j.key("model_peaks").nums(&dr.model_peaks[..dr.model_peaks.len().min(12)]);
        j.key("data_peaks").begin_arr();
        for p in &dr.data_peaks {
            j.nums(p);
        }
        j.end_arr();
        j.key("err").nums(&dr.err);
        j.key("err_kind").str(match dr.err_kind {
            ErrKind::LogRms => "log",
            ErrKind::RelRms => "rel",
        });
        match &dr.eq {
            Some(e) => {
                j.key("eq").nums(e);
            }
            None => {
                j.key("eq").null();
            }
        }
        j.key("means").nums(&dr.means);
        j.key("x0").nums(&dr.x0);
        j.end_obj();
    }

    fn equations(&self, lib: &Library, raw: &[f64]) -> Vec<String> {
        let names = lib.names(&self.sym.iter().map(|s| s.as_str()).collect::<Vec<_>>());
        let k = lib.len();
        (0..lib.d).map(|e| equation(&self.sym[e], &raw[e * k..e * k + k], &names)).collect()
    }

    pub fn select(&mut self, idx: usize) -> u32 {
        let Some(m) = self.model_at(idx) else { return self.fail("analyse first") };
        let a = self.an.as_ref().unwrap();
        let data = self.data.as_ref().unwrap();
        let (dd, k) = (data.d, a.lib.len());
        let thr = a.path.thresholds[idx];
        let raw = raw_coefficients(&a.lib, &m.coef, &a.s);
        let r2: Vec<f64> = (0..dd).map(|e| r2_of(&a.gram, e, &m.coef[e * k..e * k + k])).collect();
        let sup = loo_support(&a.theta, &a.dx, &a.gram, &a.folds, thr);
        let top2: Vec<Vec<(Vec<usize>, u32)>> = (0..dd).map(|e| loo_top2(&a.theta, &a.dx, &a.gram, &a.folds, e)).collect();
        let dr = sim::drift(&m, data);
        let names: Vec<&str> = data.names.iter().map(|s| s.as_str()).collect();
        let desc = describe(&a.lib, &raw, &names, time_unit(&data.time_name));
        let mut j = Json::new();
        j.begin_obj();
        j.key("index").int(idx as i64);
        j.key("threshold").num(thr);
        j.key("coef_scaled").nums(&m.coef);
        j.key("coef_raw").nums(&raw);
        j.key("equations").strs(&self.equations(&a.lib, &raw));
        j.key("terms").begin_arr();
        for e in 0..dd {
            let t: Vec<usize> = (0..k).filter(|&mm| m.coef[e * k + mm] != 0.0).collect();
            j.ints(&t);
        }
        j.end_arr();
        j.key("r2").nums(&r2);
        j.key("loo").begin_obj();
        j.key("kind").str(if data.n <= ROW_FOLDS_UP_TO { "rows" } else { "blocks" });
        j.key("folds").int(a.folds.ranges.len() as i64);
        j.key("support").begin_arr();
        for e in 0..dd {
            j.begin_arr();
            for c in &sup[e] {
                let t: Vec<usize> = (0..k).filter(|&mm| c.support[mm]).collect();
                j.begin_obj().key("terms").ints(&t).key("times").int(c.times as i64).end_obj();
            }
            j.end_arr();
        }
        j.end_arr();
        j.key("top2").begin_arr();
        for e in 0..dd {
            j.begin_arr();
            for (t, times) in &top2[e] {
                j.begin_obj().key("terms").ints(t).key("times").int(*times as i64).end_obj();
            }
            j.end_arr();
        }
        j.end_arr();
        j.end_obj();
        Self::write_drift(&mut j, &m, &dr, data);
        j.key("describe").strs(&desc);
        j.end_obj();
        self.out = j.s;
        self.an.as_mut().unwrap().selected = Some(idx);
        0
    }

    pub fn refine(&mut self) -> u32 {
        let Some(idx) = self.an.as_ref().and_then(|a| a.selected) else { return self.fail("select a model first") };
        let m = self.model_at(idx).unwrap();
        if m.coef.iter().all(|&c| c == 0.0) {
            return self.fail("no terms to refine");
        }
        let data = self.data.as_ref().unwrap();
        let r = refine::refine(&m, data);
        let raw = raw_coefficients(&r.model.lib, &r.model.coef, &r.model.s);
        let mut j = Json::new();
        j.begin_obj();
        j.key("ok").boolean(r.ok);
        j.key("evals").int(r.evals as i64);
        j.key("params").nums(&raw);
        j.key("equations").strs(&self.equations(&r.model.lib, &raw));
        j.key("x0").nums(&r.x0);
        Self::write_drift(&mut j, &r.model, &r.drift, data);
        j.end_obj();
        self.out = j.s;
        0
    }
}

// ---- WebAssembly exports: a single static State, used from the page's main thread. ----

static mut STATE: Option<State> = None;

#[allow(static_mut_refs)]
fn st() -> &'static mut State {
    unsafe { STATE.get_or_insert_with(State::default) }
}

/// A buffer of `len` bytes for UTF-8 CSV text.
#[no_mangle]
pub extern "C" fn input_buffer(len: u32) -> *mut u8 {
    let s = st();
    s.input = vec![0; len as usize];
    s.input.as_mut_ptr()
}

/// Parses the first `len` bytes of the input buffer. 0 on success, 1 on a parse error.
#[no_mangle]
pub extern "C" fn load(len: u32) -> u32 {
    let s = st();
    let bytes = std::mem::take(&mut s.input);
    let text = String::from_utf8_lossy(&bytes[..(len as usize).min(bytes.len())]).into_owned();
    if s.load(&text) { 0 } else { 1 }
}

#[no_mangle]
pub extern "C" fn analyse(degree: u32, trig: u32) -> u32 {
    st().analyse(degree, trig != 0)
}

#[no_mangle]
pub extern "C" fn select(threshold_index: u32) -> u32 {
    st().select(threshold_index as usize)
}

#[no_mangle]
pub extern "C" fn refine() -> u32 {
    st().refine()
}

#[no_mangle]
pub extern "C" fn output_ptr() -> *const u8 {
    st().out.as_ptr()
}

#[no_mangle]
pub extern "C" fn output_len() -> u32 {
    st().out.len() as u32
}

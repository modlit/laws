use crate::data::*;
use crate::testdata::*;

fn close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{what}[{i}]: {x} vs {y}");
    }
}

// ---- Task 2: parsing and scaling ----

const RAW: &str = include_str!("../reference/hudson-bay-lynx-hare.csv");
const PAGE: &str = include_str!("../data/lynx-hare.csv");

fn fx(name: &str) -> Result<Data, String> {
    let p = format!("{}/src/fixtures/parse/{name}", env!("CARGO_MANIFEST_DIR"));
    parse_csv(&std::fs::read_to_string(p).unwrap())
}

#[test]
fn parses_lynx_hare() {
    let d = parse_csv(RAW).unwrap();
    assert_eq!((d.n, d.d), (21, 2));
    assert_eq!(d.names, vec!["Lynx", "Hare"]);
    assert!(d.notes.is_empty(), "{:?}", d.notes);
    let p = parse_csv(PAGE).unwrap();
    assert_eq!(p.names, vec!["hare", "lynx"]);
    assert!(p.notes.is_empty());
    close(&p.x, LH_X, 0.0, "x");
    close(&p.t.iter().map(|t| t - 1900.0).collect::<Vec<_>>(), LH_T, 0.0, "t");
}

#[test]
fn scales_match() {
    close(&scales(LH_X, 21, 2), LH_SCALE, 1e-12, "scale");
    assert!(all_positive(LH_X));
}

#[test]
fn parse_good_fixtures() {
    for f in ["header_comma.csv", "tab.tsv", "semicolon_decimal_comma.csv", "comments.csv"] {
        let d = fx(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        assert_eq!((d.n, d.d), (12, 2), "{f}");
        assert!(d.notes.is_empty(), "{f}: {:?}", d.notes);
        assert!((d.x[2] - 2.3415).abs() < 1e-12, "{f}: {}", d.x[2]);
    }
    assert_eq!(fx("header_comma.csv").unwrap().names, vec!["time", "x", "y"][1..].to_vec());
    let d = fx("no_header.csv").unwrap();
    assert_eq!(d.names, vec!["x", "y"]);
    assert_eq!(d.n, 12);
}

#[test]
fn parse_notes() {
    let d = fx("uneven_t.csv").unwrap();
    assert_eq!(d.notes, vec!["time steps vary by more than 1%; derivatives use the uneven spacing"]);
    let d = fx("negative.csv").unwrap();
    assert_eq!(d.notes, vec!["some values are zero or negative, so errors are shown as relative RMS, not log units"]);
}

#[test]
fn parse_errors() {
    let cases = [
        ("one_state.csv", "need 2 or 3 measured columns after time (found 1)"),
        ("four_states.csv", "need 2 or 3 measured columns after time (found 4)"),
        ("blank_cell.csv", "row 6 has a blank or non-numeric value"),
        ("decreasing_t.csv", "time must increase (row 8)"),
        ("repeat_t.csv", "time must increase (row 8)"),
        ("too_short.csv", "at least 10 rows are needed"),
        ("zero_column.csv", "column 'b' is all zero"),
    ];
    for (f, want) in cases {
        assert_eq!(fx(f).err().as_deref(), Some(want), "{f}");
    }
    let mut big = String::from("t,a,b\n");
    for i in 0..5001 { big += &format!("{i},{},{}\n", 1.0 + (i as f64).sin(), 2.0); }
    assert_eq!(parse_csv(&big).err().as_deref(), Some("at most 5,000 rows"));
    assert_eq!(parse_csv("").err().as_deref(), Some("at least 10 rows are needed"));
}

// ---- Task 3: library and finite differences ----
use crate::deriv::finite_diff;
use crate::library::*;

fn scaled(x: &[f64], s: &[f64]) -> Vec<f64> {
    let d = s.len();
    x.iter().enumerate().map(|(i, v)| v / s[i % d]).collect()
}

#[test]
fn library_deg2_matches() {
    let lib = Library::new(2, 2, false);
    let u = scaled(LH_X, LH_SCALE);
    close(&lib.build(&u, LH_X, 21), LH_THETA2, 1e-12, "theta2");
    assert_eq!(lib.names(&["h", "l"]), LH_NAMES2);
}

#[test]
fn library_deg3_matches() {
    let lib = Library::new(2, 3, false);
    let u = scaled(LH_X, LH_SCALE);
    close(&lib.build(&u, LH_X, 21), LH_THETA3, 1e-12, "theta3");
    assert_eq!(lib.names(&["h", "l"]), LH_NAMES3);
}

#[test]
fn library_counts() {
    assert_eq!(Library::new(3, 3, true).len(), 26);
    assert_eq!(Library::new(2, 1, false).len(), 3);
    assert_eq!(
        Library::new(3, 3, false).names(&["x", "y", "z"]).join(", "),
        "1, x, y, z, x^2, x y, x z, y^2, y z, z^2, x^3, x^2 y, x^2 z, x y^2, x y z, x z^2, y^3, y^2 z, y z^2, z^3"
    );
}

#[test]
fn trig_matches() {
    let lib = Library::new(2, 2, true);
    let u = scaled(LH_X, LH_SCALE);
    let th = lib.build(&u, LH_X, 21);
    let k = lib.len();
    assert_eq!(k, 10);
    let trig: Vec<f64> = (0..21).flat_map(|i| th[i * k + 6..i * k + 10].to_vec()).collect();
    close(&trig, LH_TRIG, 1e-12, "trig");
    assert_eq!(lib.names(&["h", "l"])[6..], ["sin(h)", "cos(h)", "sin(l)", "cos(l)"]);
}

#[test]
fn fd_uniform_matches() {
    let u = scaled(LH_X, LH_SCALE);
    close(&finite_diff(LH_T, &u, 21, 2), LH_DX, 1e-12, "dx");
}

#[test]
fn fd_nonuniform_matches() {
    let u = scaled(NU_X, NU_SCALE);
    close(&finite_diff(NU_T, &u, 20, 2), NU_DX, 1e-12, "nu dx");
}

fn golden_coef(t: usize) -> &'static [f64] {
    &LH_STLSQ_COEF[t * 12..t * 12 + 12]
}

#[test]
fn raw_transform() {
    let lib = Library::new(2, 2, false);
    let raw = raw_coefficients(&lib, golden_coef(3), LH_SCALE);
    let want = [(0, 1, 0.4857), (0, 4, -0.0221), (1, 2, -0.7079), (1, 4, 0.0199)];
    for (e, k, w) in want {
        assert!((raw[e * 6 + k] - w).abs() < 1e-4, "{e} {k}: {}", raw[e * 6 + k]);
    }
    assert_eq!(raw.iter().filter(|v| **v != 0.0).count(), 4);
}

// ---- Task 4: STLSQ and the threshold path ----
use crate::linalg::*;
use crate::stlsq::*;

fn lh_gram(deg: u32, trig: bool) -> (Vec<f64>, Vec<f64>, Gram) {
    let lib = Library::new(2, deg, trig);
    let u = scaled(LH_X, LH_SCALE);
    let th = lib.build(&u, LH_X, 21);
    let dx = LH_DX.to_vec();
    let g = Gram::new(&th, &dx, 21, lib.len(), 2);
    (th, dx, g)
}

fn same_fit(got: &[f64], want: &[f64], what: &str) {
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(*a != 0.0, *b != 0.0, "{what}[{i}] support: {a} vs {b}");
        assert!((a - b).abs() <= 1e-9, "{what}[{i}]: {a} vs {b}");
    }
}

#[test]
fn cholesky_small() {
    let x = cholesky_solve(&[4.0, 2.0, 2.0, 3.0], 2, &[2.0, 1.0]).unwrap();
    close(&x, &[0.5, 0.0], 1e-15, "chol");
    assert!(cholesky_solve(&[1.0, 1.0, 1.0, 1.0], 2, &[1.0, 1.0]).is_none());
}

#[test]
fn stlsq_matches_pysindy_deg2() {
    let (_, _, g) = lh_gram(2, false);
    for (t, &thr) in LH_STLSQ_THR.iter().enumerate() {
        let f = stlsq(&g, thr, 0.05, 20);
        same_fit(&f.coef, golden_coef(t), &format!("thr {thr}"));
    }
}

#[test]
fn stlsq_matches_deg3() {
    let (_, _, g) = lh_gram(3, false);
    for (t, &thr) in LH3_STLSQ_THR.iter().enumerate() {
        let f = stlsq(&g, thr, 0.05, 20);
        same_fit(&f.coef, &LH3_STLSQ_COEF[t * 20..t * 20 + 20], &format!("deg3 thr {thr}"));
    }
}

#[test]
fn stlsq_matches_trig() {
    let (_, _, g) = lh_gram(2, true);
    same_fit(&stlsq(&g, 0.2, 0.05, 20).coef, LHT_STLSQ_COEF, "trig");
}

#[test]
fn stlsq_nonuniform() {
    let lib = Library::new(2, 2, false);
    let u = scaled(NU_X, NU_SCALE);
    let th = lib.build(&u, NU_X, 20);
    let dx = finite_diff(NU_T, &u, 20, 2);
    let g = Gram::new(&th, &dx, 20, 6, 2);
    same_fit(&stlsq(&g, 0.2, 0.05, 20).coef, NU_STLSQ_COEF_02, "nu");
}

fn support_of(c: &[f64]) -> Vec<bool> {
    c.iter().map(|v| *v != 0.0).collect()
}

#[test]
fn path_bands_lynx_hare() {
    let (_, _, g) = lh_gram(2, false);
    let p = threshold_path(&g);
    assert_eq!(p.step, 0.01);
    let at = |x: f64| p.thresholds.iter().position(|&t| t == x).unwrap_or_else(|| panic!("{x} not on grid"));
    let lv = support_of(golden_coef(3));
    let bands = bands(&p);
    let b = bands.iter().find(|b| b.lo <= 0.2 && 0.2 <= b.hi).unwrap();
    assert_eq!(b.support, lv);
    // PySINDy agrees on the 0.01 grid: 0.18 and 0.33 differ, 0.19 to 0.32 are Lotka-Volterra (ref.py).
    assert_eq!((b.lo, b.hi), (0.19, 0.32));
    let s40 = support_of(&p.coef[at(0.4)]);
    assert!(s40[..6].iter().all(|v| !v));
    assert_eq!(s40[6..], [false, false, true, false, true, false]);
    for (i, &t) in p.thresholds.iter().enumerate() {
        if t >= 0.5 {
            assert!(p.coef[i].iter().all(|v| *v == 0.0), "{t}");
        }
    }
    same_fit(&p.coef[at(0.2)], golden_coef(3), "path 0.2");
}

#[test]
fn gram_downdate_exact() {
    let (th, dx, g) = lh_gram(2, false);
    let mut th2 = th.clone();
    th2.drain(5 * 6..6 * 6);
    let mut dx2 = dx.clone();
    dx2.drain(5 * 2..6 * 2);
    let a = g.without(&th, &dx, 5..6);
    let b = Gram::new(&th2, &dx2, 20, 6, 2);
    assert_eq!(a.n, 20);
    close(&a.g, &b.g, 1e-12, "g");
    close(&a.b, &b.b, 1e-12, "b");
    close(&a.yy, &b.yy, 1e-12, "yy");
    close(&a.ysum, &b.ysum, 1e-12, "ysum");
}

#[test]
fn singular_reported() {
    // Columns 1 and 2 identical.
    let n = 15;
    let mut th = Vec::new();
    let mut dx = Vec::new();
    for i in 0..n {
        let x = i as f64 * 0.3;
        th.extend([1.0, x, x, x * x]);
        dx.push(2.0 * x + 0.1 * (i as f64).sin());
    }
    let g = Gram::new(&th, &dx, n, 4, 1);
    let f = stlsq(&g, 0.01, 0.05, 20);
    assert!(f.singular);
    assert!(f.coef.iter().all(|v| v.is_finite()));
}

// ---- Task 5: rivals and leave-one-out ----
use crate::rivals::*;

#[test]
fn rivals_match_pysindy() {
    let (_, _, g) = lh_gram(2, false);
    for e in 0..2 {
        let r = rivals(&g, e);
        assert_eq!(r.len(), 21);
        for (s, terms) in LH_R2_TERMS.chunks(2).enumerate() {
            let want: Vec<usize> = terms.iter().copied().filter(|&t| t != usize::MAX).collect();
            let got = r.iter().find(|x| x.terms == want).unwrap();
            assert!((got.r2 - LH_R2[s * 2 + e]).abs() < 1e-9, "{want:?}: {} vs {}", got.r2, LH_R2[s * 2 + e]);
        }
        let top: Vec<Vec<usize>> = r[..4].iter().map(|x| x.terms.clone()).collect();
        let want: [[usize; 2]; 4] = if e == 0 { [[1, 4], [0, 2], [0, 5], [3, 4]] } else { [[2, 4], [0, 1], [0, 3], [1, 3]] };
        assert_eq!(top, want.iter().map(|w| w.to_vec()).collect::<Vec<_>>(), "eq {e}");
    }
    let r = rivals(&g, 0);
    assert!((r[0].r2 - 0.9251).abs() < 5e-5 && (r[1].r2 - 0.8443).abs() < 5e-5);
    assert!((r[2].r2 - 0.7778).abs() < 5e-5 && (r[3].r2 - 0.753).abs() < 5e-4);
    let c = golden_coef(3);
    assert!((r2_of(&g, 0, &c[..6]) - r[0].r2).abs() < 1e-9);
}

fn mask_of(s: &[bool]) -> u32 {
    s.iter().enumerate().filter(|(_, &b)| b).map(|(j, _)| 1u32 << j).sum()
}

fn check_loo(thr: f64, want_rows: &[u32], want: [&[(u32, u32)]; 2]) {
    let (th, dx, g) = lh_gram(2, false);
    let f = folds(21);
    let rows = loo_support_rows(&th, &dx, &g, &f, thr);
    for (i, r) in rows.iter().enumerate() {
        for e in 0..2 {
            assert_eq!(mask_of(&r[e * 6..e * 6 + 6]), want_rows[i * 2 + e], "drop {i} eq {e}");
        }
    }
    let counts = loo_support(&th, &dx, &g, &f, thr);
    for e in 0..2 {
        let got: Vec<(u32, u32)> = counts[e].iter().map(|c| (mask_of(&c.support), c.times)).collect();
        assert_eq!(got, want[e], "eq {e}");
    }
}

#[test]
fn loo_stlsq_02() {
    check_loo(0.2, LH_LOO_STLSQ_02, [&[(18, 21)], &[(20, 19), (53, 1), (63, 1)]]);
}

#[test]
fn loo_stlsq_03() {
    check_loo(0.3, LH_LOO_STLSQ_03, [&[(18, 19), (0, 2)], &[(20, 21)]]);
}

#[test]
fn loo_top2_counts() {
    let (th, dx, g) = lh_gram(2, false);
    let f = folds(21);
    for (e, want) in [(0, vec![1, 4]), (1, vec![2, 4])] {
        assert_eq!(loo_top2(&th, &dx, &g, &f, e), vec![(want, 21)]);
    }
    let rows: Vec<usize> = (0..21).flat_map(|i| (0..2).flat_map(move |e| top2_of(e, i))).collect();
    assert_eq!(rows, LH_LOO_TOP2);
    fn top2_of(e: usize, i: usize) -> Vec<usize> {
        let (th, dx, g) = lh_gram(2, false);
        best_pair(&g.without(&th, &dx, i..i + 1), e).unwrap()
    }
}

#[test]
fn folds_switch() {
    assert_eq!(folds(500).ranges.len(), 500);
    let f = folds(501);
    assert_eq!(f.ranges.len(), 50);
    assert_eq!(f.ranges.last().unwrap().end, 501);
    assert_eq!(f.ranges.iter().map(|r| r.len()).sum::<usize>(), 501);
}

#[test]
fn budget_5000_rows() {
    // Timing only: a deterministic sum of sines, never shipped or shown.
    let n = 5000;
    let t: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
    let x: Vec<f64> = t
        .iter()
        .flat_map(|&s| [2.0 + (1.3 * s).sin() + 0.3 * (3.1 * s).cos(), 3.0 + (0.7 * s).cos(), 1.5 + 0.5 * (2.2 * s).sin()])
        .collect();
    let start = std::time::Instant::now();
    let sc = crate::data::scales(&x, n, 3);
    let u = scaled(&x, &sc);
    let lib = Library::new(3, 3, true);
    assert_eq!(lib.len(), 26);
    let th = lib.build(&u, &x, n);
    let dx = finite_diff(&t, &u, n, 3);
    let g = Gram::new(&th, &dx, n, 26, 3);
    let p = threshold_path(&g);
    let _b = bands(&p);
    for e in 0..3 {
        let _ = rivals(&g, e);
    }
    let f = folds(n);
    let _ = loo_support(&th, &dx, &g, &f, 0.2);
    for e in 0..3 {
        let _ = loo_top2(&th, &dx, &g, &f, e);
    }
    let ms = start.elapsed().as_secs_f64() * 1e3;
    eprintln!("budget: {ms:.1} ms, {} thresholds", p.thresholds.len());
    assert!(ms < 200.0, "{ms} ms");
}

// ---- Task 6: forward run, drift, equilibrium and reading ----
use crate::describe::describe;
use crate::sim::*;

fn lh_data() -> crate::data::Data {
    parse_csv(PAGE).unwrap()
}

fn lh_model(t: usize) -> Model {
    Model { lib: Library::new(2, 2, false), coef: golden_coef(t).to_vec(), s: LH_SCALE.to_vec() }
}

#[test]
fn forward_matches_pysindy() {
    let m = lh_model(3);
    let d = lh_data();
    let guard = vec![1e6; 2];
    let (sim, end) = rk45(&m, &d.x[..2], d.t[0], &d.t, 1e-9, 1e-9, &guard);
    assert_eq!(end, RunEnd::Done);
    close(&sim, LH_SIM, 1e-5, "sim");
}

#[test]
fn period_and_error() {
    let dr = drift(&lh_model(3), &lh_data());
    assert_eq!(dr.end, RunEnd::Done);
    let p = dr.model_period.unwrap();
    assert!((p - 12.12).abs() < 0.02, "period {p}");
    assert!((p - LH_PERIOD).abs() < 0.01, "period {p} vs {LH_PERIOD}");
    assert_eq!(dr.err_kind, ErrKind::LogRms);
    assert!((dr.err[0] - 0.865).abs() < 0.002 && (dr.err[1] - 1.034).abs() < 0.002, "{:?}", dr.err);
}

fn lv_model(p: &[f64]) -> Model {
    // Raw-unit Lotka-Volterra with s = 1, so scaled coefficients are raw ones.
    let mut c = vec![0.0; 12];
    c[1] = p[0];
    c[4] = -p[1];
    c[6 + 2] = -p[2];
    c[6 + 4] = p[3];
    Model { lib: Library::new(2, 2, false), coef: c, s: vec![1.0, 1.0] }
}

#[test]
fn stan_check() {
    let dr = drift_from(&lv_model(LH_STAN_P), &lh_data(), LH_STAN_X0);
    let p = dr.model_period.unwrap();
    assert!((p - 10.16).abs() < 0.02, "{p}");
    assert!((dr.err[0] - 0.225).abs() < 0.002 && (dr.err[1] - 0.223).abs() < 0.002, "{:?}", dr.err);
}

#[test]
fn data_peaks() {
    let dr = drift(&lh_model(3), &lh_data());
    assert_eq!(dr.data_peaks, vec![vec![1903.0, 1913.0], vec![1904.0, 1915.0]]);
}

#[test]
fn equilibrium_lv() {
    let dr = drift(&lh_model(3), &lh_data());
    let eq = dr.eq.unwrap();
    assert!((eq[0] - 35.51).abs() < 0.01 && (eq[1] - 21.93).abs() < 0.01, "{eq:?}");
    close(&eq, LH_EQ, 1e-8, "eq");
    assert!((dr.means[0] - 34.08).abs() < 0.005 && (dr.means[1] - 20.17).abs() < 0.005);
}

fn one_state(c1: f64, c2: f64) -> Model {
    // dx/dt = c1 x + c2 x^2 (d = 2 so the library is valid; y has dy/dt = 0).
    let mut c = vec![0.0; 12];
    c[1] = c1;
    c[3] = c2;
    Model { lib: Library::new(2, 2, false), coef: c, s: vec![1.0, 1.0] }
}

#[test]
fn blow_up_reported() {
    let m = one_state(0.0, 1.0);
    let t: Vec<f64> = (0..21).map(|i| i as f64 * 0.1).collect();
    let (sim, end) = rk45(&m, &[1.0, 1.0], 0.0, &t, 1e-9, 1e-9, &[10.0, 10.0]);
    match end {
        RunEnd::BlowUp { t } => assert!(t < 1.0 && t > 0.85, "{t}"),
        _ => panic!("no blow-up"),
    }
    assert!(sim.len() / 2 < 21 && sim.len() / 2 >= 9);
}

/// x' = a x − y, y' = x + a y: a spiral that grows slowly. Bounded over t ∈ [0, 20], it leaves
/// ten times the data's range near t ≈ 66, inside the 10× run.
fn growing_spiral() -> (Model, crate::data::Data) {
    let a = 0.05;
    let mut c = vec![0.0; 12];
    c[1] = a;
    c[2] = -1.0;
    c[6 + 1] = 1.0;
    c[6 + 2] = a;
    let m = Model { lib: Library::new(2, 2, false), coef: c, s: vec![1.0, 1.0] };
    let n = 201;
    let t: Vec<f64> = (0..n).map(|i| i as f64 * 0.1).collect();
    let x: Vec<f64> = t.iter().flat_map(|&t| { let r = (a * t).exp(); [r * t.cos(), r * t.sin()] }).collect();
    let data = crate::data::Data { t, x, n, d: 2, names: vec!["x".into(), "y".into()], time_name: "t".into(), notes: vec![] };
    (m, data)
}

#[test]
fn late_blow_up_reported() {
    let (m, data) = growing_spiral();
    let dr = drift(&m, &data);
    assert_eq!(dr.end, RunEnd::Done);
    match dr.long_end {
        RunEnd::BlowUp { t } => assert!(t > 20.0 && t < 200.0, "{t}"),
        ref e => panic!("long run not reported as a blow-up: {e:?}"),
    }
    assert_eq!(dr.model_period, None, "a period from a run that blows up");
}

#[test]
fn stall_is_not_a_blow_up() {
    // Very stiff decay: explicit steps stay tiny, so the run hits the step limit, not the guard.
    let m = one_state(-1e7, 0.0);
    let t: Vec<f64> = (0..11).map(|i| i as f64 * 0.1).collect();
    let (_, end) = rk45(&m, &[1.0, 1.0], 0.0, &t, 1e-9, 1e-9, &[10.0, 10.0]);
    match end {
        RunEnd::Stall { t } => assert!(t < 1.0, "{t}"),
        e => panic!("expected a stall, got {e:?}"),
    }
}

#[test]
fn no_cycle() {
    let mut d = lh_data();
    for v in d.x.iter_mut() {
        *v = 1.0 + *v / 100.0;
    }
    let dr = drift(&one_state(-1.0, 0.0), &d);
    assert_eq!(dr.model_period, None);
}

#[test]
fn describe_lv() {
    let lib = Library::new(2, 2, false);
    let raw = raw_coefficients(&lib, golden_coef(3), LH_SCALE);
    let s = describe(&lib, &raw, &["hare", "lynx"], "year");
    assert!(s[0].contains("grows by itself at 0.49"), "{}", s[0]);
    assert!(s[0].contains("falls in proportion to hare × lynx"), "{}", s[0]);
    assert!(s[1].contains("declines by itself at 0.71"), "{}", s[1]);
    assert!(s[1].contains("rises in proportion to"), "{}", s[1]);
    let z = describe(&lib, &vec![0.0; 12], &["hare", "lynx"], "year");
    assert_eq!(z[0], "no terms survive: hare looks constant at this threshold");
}

// ---- Task 7: trajectory refinement ----
use crate::refine::refine;

#[test]
fn refine_matches_scipy() {
    let d = lh_data();
    let r = refine(&lh_model(3), &d);
    assert!(r.ok);
    let lib = &r.model.lib;
    let raw = raw_coefficients(lib, &r.model.coef, &r.model.s);
    let p = [raw[1], -raw[4], -raw[6 + 2], raw[6 + 4]];
    for i in 0..4 {
        assert!((p[i] / LH_REFINE_P[i] - 1.0).abs() < 0.005, "p{i}: {} vs {}", p[i], LH_REFINE_P[i]);
    }
    for j in 0..2 {
        assert!((r.x0[j] / LH_REFINE_X0[j] - 1.0).abs() < 0.005, "x0 {j}: {} vs {}", r.x0[j], LH_REFINE_X0[j]);
    }
    let per = r.drift.model_period.unwrap();
    assert!((per - 10.29).abs() < 0.05, "period {per}");
    assert!((r.drift.err[0] - 0.218).abs() < 0.003 && (r.drift.err[1] - 0.220).abs() < 0.003, "{:?}", r.drift.err);
    assert!(r.evals <= 100, "{} evals", r.evals);
    eprintln!("refine: {p:?} x0 {:?} period {per} err {:?} evals {}", r.x0, r.drift.err, r.evals);
}

// ---- Task 8: the WASM interface ----

#[derive(Debug, Clone, PartialEq)]
enum J {
    Null,
    B(bool),
    N(f64),
    S(String),
    A(Vec<J>),
    O(Vec<(String, J)>),
}

impl J {
    fn get(&self, k: &str) -> &J {
        match self {
            J::O(v) => &v.iter().find(|(a, _)| a == k).unwrap_or_else(|| panic!("no key {k}")).1,
            _ => panic!("not an object"),
        }
    }
    fn at(&self, i: usize) -> &J {
        match self {
            J::A(v) => &v[i],
            _ => panic!("not an array"),
        }
    }
    fn n(&self) -> f64 {
        match self {
            J::N(x) => *x,
            _ => panic!("not a number: {self:?}"),
        }
    }
    fn arr(&self) -> &Vec<J> {
        match self {
            J::A(v) => v,
            _ => panic!("not an array"),
        }
    }
    fn s(&self) -> &str {
        match self {
            J::S(x) => x,
            _ => panic!("not a string"),
        }
    }
}

fn parse_json(s: &str) -> J {
    fn ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && (b[*i] as char).is_whitespace() {
            *i += 1;
        }
    }
    fn val(b: &[u8], i: &mut usize) -> J {
        ws(b, i);
        match b[*i] {
            b'{' => {
                *i += 1;
                let mut v = Vec::new();
                loop {
                    ws(b, i);
                    if b[*i] == b'}' {
                        *i += 1;
                        break;
                    }
                    let J::S(k) = val(b, i) else { panic!("key") };
                    ws(b, i);
                    assert_eq!(b[*i], b':');
                    *i += 1;
                    v.push((k, val(b, i)));
                    ws(b, i);
                    if b[*i] == b',' {
                        *i += 1;
                    }
                }
                J::O(v)
            }
            b'[' => {
                *i += 1;
                let mut v = Vec::new();
                loop {
                    ws(b, i);
                    if b[*i] == b']' {
                        *i += 1;
                        break;
                    }
                    v.push(val(b, i));
                    ws(b, i);
                    if b[*i] == b',' {
                        *i += 1;
                    }
                }
                J::A(v)
            }
            b'"' => {
                *i += 1;
                let mut out = Vec::new();
                while b[*i] != b'"' {
                    if b[*i] == b'\\' {
                        *i += 1;
                    }
                    out.push(b[*i]);
                    *i += 1;
                }
                *i += 1;
                J::S(String::from_utf8(out).unwrap())
            }
            b't' => {
                *i += 4;
                J::B(true)
            }
            b'f' => {
                *i += 5;
                J::B(false)
            }
            b'n' => {
                *i += 4;
                J::Null
            }
            _ => {
                let st = *i;
                while *i < b.len() && b"+-0123456789.eE".contains(&b[*i]) {
                    *i += 1;
                }
                J::N(std::str::from_utf8(&b[st..*i]).unwrap().parse().unwrap())
            }
        }
    }
    let mut i = 0;
    let v = val(s.as_bytes(), &mut i);
    ws(s.as_bytes(), &mut i);
    assert_eq!(i, s.len(), "trailing text");
    v
}

fn out() -> J {
    let p = crate::output_ptr();
    let n = crate::output_len() as usize;
    let s = unsafe { std::str::from_utf8(std::slice::from_raw_parts(p, n)).unwrap() };
    parse_json(s)
}

fn load_text(text: &str) -> u32 {
    let ptr = crate::input_buffer(text.len() as u32);
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), ptr, text.len()) };
    crate::load(text.len() as u32)
}

#[test]
fn exports_round_trip() {
    // The exports share one static State: this is the only test that uses them.
    assert_eq!(load_text("t,a\n1,2\n"), 1);
    assert_eq!(out().get("error").s(), "need 2 or 3 measured columns after time (found 1)");
    assert_eq!(load_text(PAGE), 0);
    let l = out();
    assert_eq!(l.get("n").n(), 21.0);
    assert_eq!(l.get("symbols").arr(), &vec![J::S("H".into()), J::S("L".into())]);
    assert_eq!(crate::analyse(2, 0), 0);
    let a = out();
    let thr = a.get("thresholds").arr();
    let idx = thr.iter().position(|t| t.n() == 0.2).unwrap();
    assert_eq!(a.get("default_index").n() as usize, idx);
    assert_eq!(a.get("step").n(), 0.01);
    assert!((a.get("rivals").at(0).at(0).get("r2").n() - 0.9251).abs() < 5e-5);
    assert_eq!(crate::select(idx as u32), 0);
    let s = out();
    let raw: Vec<f64> = s.get("coef_raw").arr().iter().map(|v| v.n()).collect();
    assert_eq!(raw.iter().filter(|v| **v != 0.0).count(), 4);
    for (i, w) in [(1, 0.4857), (4, -0.0221), (8, -0.7079), (10, 0.0199)] {
        assert!((raw[i] - w).abs() < 1e-4, "{i}: {}", raw[i]);
    }
    let loo = s.get("loo");
    assert_eq!(loo.get("kind").s(), "rows");
    assert_eq!(loo.get("support").at(0).at(0).get("times").n(), 21.0);
    assert_eq!(loo.get("support").at(1).at(0).get("times").n(), 19.0);
    assert_eq!(loo.get("top2").at(1).at(0).get("times").n(), 21.0);
    let p = s.get("drift").get("period").n();
    assert!((p - 12.12).abs() < 0.02, "{p}");
    assert_eq!(s.get("equations").at(0).s(), "dH/dt = 0.486 H − 0.0221 H L");
    assert_eq!(s.get("equations").at(1).s(), "dL/dt = −0.708 L + 0.0199 H L");
    eprintln!("describe: {:?}", s.get("describe"));
    assert_eq!(crate::refine(), 0);
    let r = out();
    assert_eq!(r.get("ok"), &J::B(true));
    let rp = r.get("drift").get("period").n();
    assert!((rp - 10.29).abs() < 0.05, "{rp}");
}

#[test]
fn symbols_unique() {
    let n = |v: &[&str]| crate::symbols(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert_eq!(n(&["hare", "lynx"]), vec!["H", "L"]);
    assert_eq!(n(&["x", "y", "z"]), vec!["X", "Y", "Z"]);
    assert_eq!(n(&["angle", "omega", "amp"]), vec!["A", "O", "AM"]);
}

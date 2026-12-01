//! Pasted CSV text to a time column plus 2 or 3 measured columns, and the column scales.

pub const MIN_ROWS: usize = 10;
pub const MAX_ROWS: usize = 5000;

#[derive(Clone, Debug)]
pub struct Data {
    pub t: Vec<f64>,
    /// n × d, row-major.
    pub x: Vec<f64>,
    pub n: usize,
    pub d: usize,
    pub names: Vec<String>,
    /// The time column's header ("t" without one).
    pub time_name: String,
    pub notes: Vec<String>,
}

pub const NOTE_UNEVEN: &str = "time steps vary by more than 1%; derivatives use the uneven spacing";
pub const NOTE_NONPOS: &str = "some values are zero or negative, so errors are shown as relative RMS, not log units";

#[derive(Clone, Copy, PartialEq)]
enum Delim {
    Comma,
    Semicolon,
    Tab,
    Space,
}

fn split(line: &str, delim: Delim) -> Vec<String> {
    match delim {
        Delim::Comma => line.split(',').map(|c| c.trim().to_string()).collect(),
        Delim::Semicolon => line.split(';').map(|c| c.trim().replace(',', ".")).collect(),
        Delim::Tab => line.split('\t').map(|c| c.trim().to_string()).collect(),
        Delim::Space => line.split_whitespace().map(|c| c.to_string()).collect(),
    }
}

fn num(cell: &str) -> Option<f64> {
    let c = cell.trim().trim_matches('"');
    if c.is_empty() {
        return None;
    }
    c.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parses pasted text. The `Err` is a plain message for the page.
pub fn parse_csv(text: &str) -> Result<Data, String> {
    let lines: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim_end_matches('\r')))
        .filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .collect();
    if lines.is_empty() {
        return Err(format!("at least {MIN_ROWS} rows are needed"));
    }
    let first = lines[0].1;
    let delim = if first.contains('\t') {
        Delim::Tab
    } else if first.contains(';') {
        Delim::Semicolon
    } else if first.contains(',') {
        Delim::Comma
    } else {
        Delim::Space
    };
    let head = split(first, delim);
    let has_header = head.iter().any(|c| num(c).is_none());
    let cols = head.len();
    if cols < 3 || cols > 4 {
        return Err(format!("need 2 or 3 measured columns after time (found {})", cols.saturating_sub(1)));
    }
    let d = cols - 1;
    let names: Vec<String> = if has_header {
        head[1..].iter().map(|c| c.trim_matches('"').to_string()).collect()
    } else {
        ["x", "y", "z"][..d].iter().map(|s| s.to_string()).collect()
    };
    let time_name = if has_header { head[0].trim_matches('"').to_string() } else { "t".to_string() };
    let body = if has_header { &lines[1..] } else { &lines[..] };
    if body.len() > MAX_ROWS {
        return Err("at most 5,000 rows".into());
    }
    let mut t = Vec::with_capacity(body.len());
    let mut x = Vec::with_capacity(body.len() * d);
    for &(ln, line) in body {
        let cells = split(line, delim);
        let vals: Vec<Option<f64>> = cells.iter().map(|c| num(c)).collect();
        if cells.len() != cols || vals.iter().any(|v| v.is_none()) {
            return Err(format!("row {ln} has a blank or non-numeric value"));
        }
        if let Some(&prev) = t.last() {
            if vals[0].unwrap() <= prev {
                return Err(format!("time must increase (row {ln})"));
            }
        }
        t.push(vals[0].unwrap());
        x.extend(vals[1..].iter().map(|v| v.unwrap()));
    }
    let n = t.len();
    if n < MIN_ROWS {
        return Err(format!("at least {MIN_ROWS} rows are needed"));
    }
    for j in 0..d {
        if (0..n).all(|i| x[i * d + j] == 0.0) {
            return Err(format!("column '{}' is all zero", names[j]));
        }
    }
    let mut notes = Vec::new();
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for w in t.windows(2) {
        let h = w[1] - w[0];
        lo = lo.min(h);
        hi = hi.max(h);
    }
    if hi - lo > 0.01 * lo {
        notes.push(NOTE_UNEVEN.to_string());
    }
    if !all_positive(&x) {
        notes.push(NOTE_NONPOS.to_string());
    }
    Ok(Data { t, x, n, d, names, time_name, notes })
}

/// s_j = mean(|x_j|).
pub fn scales(x: &[f64], n: usize, d: usize) -> Vec<f64> {
    (0..d).map(|j| (0..n).map(|i| x[i * d + j].abs()).sum::<f64>() / n as f64).collect()
}

pub fn all_positive(x: &[f64]) -> bool {
    x.iter().all(|&v| v > 0.0)
}

/// The unit a time header names, for sentences like "grows by itself at 0.49 per year".
pub fn time_unit(time_name: &str) -> &'static str {
    let h = time_name.to_lowercase();
    let h = h.trim();
    for (key, unit) in [("year", "year"), ("yr", "year"), ("month", "month"), ("week", "week"), ("day", "day"), ("hour", "hour"), ("min", "minute"), ("sec", "second"), ("ms", "millisecond")] {
        if h.contains(key) {
            return unit;
        }
    }
    if h.ends_with("(s)") || h.ends_with("[s]") || h == "s" {
        return "second";
    }
    "unit of time"
}

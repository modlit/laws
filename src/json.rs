//! A small JSON writer: objects, arrays, numbers to 6 significant figures, escaped strings.

pub struct Json {
    pub s: String,
    first: Vec<bool>,
}

impl Default for Json {
    fn default() -> Self {
        Self::new()
    }
}

impl Json {
    pub fn new() -> Self {
        Json { s: String::new(), first: Vec::new() }
    }

    fn sep(&mut self) {
        if let Some(f) = self.first.last_mut() {
            if !*f {
                self.s.push(',');
            }
            *f = false;
        }
    }

    pub fn begin_obj(&mut self) -> &mut Self {
        self.sep();
        self.s.push('{');
        self.first.push(true);
        self
    }

    pub fn end_obj(&mut self) -> &mut Self {
        self.s.push('}');
        self.first.pop();
        self
    }

    pub fn begin_arr(&mut self) -> &mut Self {
        self.sep();
        self.s.push('[');
        self.first.push(true);
        self
    }

    pub fn end_arr(&mut self) -> &mut Self {
        self.s.push(']');
        self.first.pop();
        self
    }

    /// An object key; the next value written belongs to it.
    pub fn key(&mut self, k: &str) -> &mut Self {
        self.sep();
        push_str(&mut self.s, k);
        self.s.push(':');
        // The value that follows must not write a separator.
        if let Some(f) = self.first.last_mut() {
            *f = true;
        }
        self
    }

    pub fn num(&mut self, v: f64) -> &mut Self {
        self.sep();
        self.s.push_str(&fmt_num(v));
        self.after_value();
        self
    }

    pub fn int(&mut self, v: i64) -> &mut Self {
        self.sep();
        self.s.push_str(&v.to_string());
        self.after_value();
        self
    }

    pub fn boolean(&mut self, v: bool) -> &mut Self {
        self.sep();
        self.s.push_str(if v { "true" } else { "false" });
        self.after_value();
        self
    }

    pub fn null(&mut self) -> &mut Self {
        self.sep();
        self.s.push_str("null");
        self.after_value();
        self
    }

    pub fn str(&mut self, v: &str) -> &mut Self {
        self.sep();
        push_str(&mut self.s, v);
        self.after_value();
        self
    }

    fn after_value(&mut self) {
        if let Some(f) = self.first.last_mut() {
            *f = false;
        }
    }

    pub fn nums(&mut self, v: &[f64]) -> &mut Self {
        self.begin_arr();
        for &x in v {
            self.num(x);
        }
        self.end_arr()
    }

    pub fn ints(&mut self, v: &[usize]) -> &mut Self {
        self.begin_arr();
        for &x in v {
            self.int(x as i64);
        }
        self.end_arr()
    }

    pub fn strs<S: AsRef<str>>(&mut self, v: &[S]) -> &mut Self {
        self.begin_arr();
        for x in v {
            self.str(x.as_ref());
        }
        self.end_arr()
    }

    pub fn opt_num(&mut self, v: Option<f64>) -> &mut Self {
        match v {
            Some(x) => self.num(x),
            None => self.null(),
        }
    }
}

pub fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return "null".into();
    }
    let r: f64 = format!("{v:.5e}").parse().unwrap_or(v);
    if r == 0.0 {
        return "0".into();
    }
    if r.abs() >= 1e-4 && r.abs() < 1e15 {
        format!("{r}")
    } else {
        format!("{r:e}")
    }
}

fn push_str(s: &mut String, v: &str) {
    s.push('"');
    for c in v.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if (c as u32) < 0x20 => s.push_str(&format!("\\u{:04x}", c as u32)),
            c => s.push(c),
        }
    }
    s.push('"');
}

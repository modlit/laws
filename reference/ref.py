"""Reference fixtures for the laws engine, from PySINDy 2.0.0 (and scipy for the forward run
and the trajectory refinement), on the Hudson's Bay lynx-hare pelt counts, 1900-1920.

Run (from the repo root):
  nice <venv>/bin/python -I reference/ref.py reference/hudson-bay-lynx-hare.csv

The venv needs pysindy==2.0.0, scikit-learn==1.5.2 (below 1.6), numpy and scipy.
Writes src/testdata.rs, data/lynx-hare.csv and THIRD-PARTY-NOTICES,
asserts every golden value in the plan, and ends with "FAILS: none".
"""

import itertools
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pysindy as ps
import scipy
import sklearn
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
FAILS = []

print("pysindy", ps.__version__, "sklearn", sklearn.__version__, "numpy", np.__version__, "scipy", scipy.__version__)
if ps.__version__ != "2.0.0" or tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 6):
    sys.exit("need pysindy 2.0.0 and scikit-learn below 1.6")


def check(label, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  {'OK ' if ok else 'BAD'} {label}: got {got:.4f} want {want} (tol {tol})")
    if not ok:
        FAILS.append(label)


def truth(label, ok):
    print(f"  {'OK ' if ok else 'BAD'} {label}")
    if not ok:
        FAILS.append(label)


SRC = Path(sys.argv[1]).read_text()
d = np.loadtxt(sys.argv[1], delimiter=",", comments="#", skiprows=3)
years = d[:, 0]
t = years - 1900
X = d[:, [2, 1]]  # Hare, Lynx
n = len(t)
s = np.abs(X).mean(0)
U = X / s
print("means", s.round(2))
check("hare mean", s[0], 34.08, 0.005)
check("lynx mean", s[1], 20.17, 0.005)

FD = ps.FiniteDifference(order=2)


def lib_names(deg, sym):
    lib = ps.PolynomialLibrary(degree=deg).fit(np.zeros((3, len(sym))))
    return lib.get_feature_names(sym)


def theta(deg, u):
    return np.asarray(ps.PolynomialLibrary(degree=deg).fit(u).transform(u))


def trig(x):
    return np.asarray(ps.FourierLibrary(n_frequencies=1).fit(x).transform(x))


def sindy(u, tt, thr, deg=2):
    m = ps.SINDy(
        feature_library=ps.PolynomialLibrary(degree=deg),
        optimizer=ps.STLSQ(threshold=thr),
        differentiation_method=ps.FiniteDifference(order=2),
    )
    m.fit(u, t=tt, feature_names=["h", "l"])
    return m


TH2, TH3, TRIG = theta(2, U), theta(3, U), trig(X)
DX = np.asarray(FD._differentiate(U, t))
NAMES2, NAMES3 = lib_names(2, ["h", "l"]), lib_names(3, ["h", "l"])
print("names2", NAMES2)
print("trig names", ps.FourierLibrary(n_frequencies=1).fit(X).get_feature_names(["h", "l"]))

# Threshold path, degree 2
THR = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.45, 0.50]
COEF = {}
print("\n[path]")
for thr in THR:
    m = sindy(U, t, thr)
    COEF[thr] = m.coefficients()
    print(f"  {thr:.2f}", m.equations(precision=4))
    truth(f"  model Theta equals ours at {thr}", np.allclose(np.asarray(m.feature_library.transform(U)), TH2))
C = COEF[0.20]
ih, il, ihh, ihl, ill = (NAMES2.index(k) for k in ("h", "l", "h^2", "h l", "l^2"))
check("H' h", C[0, ih], 0.4857, 5e-5)
check("H' hl", C[0, ihl], -0.4466, 5e-5)
check("L' l", C[1, il], -0.7079, 5e-5)
check("L' hl", C[1, ihl], 0.6793, 5e-5)
truth("4 nonzero at 0.2", (C != 0).sum() == 4)
a, b, c, dd = C[0, ih], -C[0, ihl] / s[1], -C[1, il], C[1, ihl] / s[0]
check("raw a", a, 0.4857, 5e-5)
check("raw b", b, 0.0221, 5e-5)
check("raw c", c, 0.7079, 5e-5)
check("raw d", dd, 0.0199, 5e-5)


def sup(cf):
    return [tuple(int(j) for j in np.flatnonzero(cf[e])) for e in range(cf.shape[0])]


LV = [(ih, ihl), (il, ihl)]
truth("0.05: 10 terms", (COEF[0.05] != 0).sum() == 10)
truth("0.10 supports", sup(COEF[0.10]) == [(ih, ihl), (0, il, ihh, ihl, ill)])
truth("0.15 supports", sup(COEF[0.15]) == [(ih, ihl), (0, il, ihl, ill)])
for thr in (0.20, 0.25, 0.30):
    truth(f"{thr} LV", sup(COEF[thr]) == LV)
for thr in (0.40, 0.45):
    truth(f"{thr} H' empty, L' LV", sup(COEF[thr]) == [(), (il, ihl)])
truth("0.50 empty", not COEF[0.50].any())
# On the page's 0.01 grid the Lotka-Volterra band runs from 0.19 to 0.32.
for thr, want in ((0.18, False), (0.19, True), (0.32, True), (0.33, False)):
    truth(f"{thr} LV is {want}", (sup(sindy(U, t, thr).coefficients()) == LV) == want)

COEF3 = {thr: sindy(U, t, thr, 3).coefficients() for thr in (0.1, 0.2, 0.3)}
for thr, cf in COEF3.items():
    print(f"  deg3 {thr}: {sup(cf)}")
THT = np.hstack([TH2, TRIG])
COEFT = ps.STLSQ(threshold=0.2).fit(THT, DX).coef_
print("  trig 0.2:", sup(COEFT))

# Exhaustive 1- and 2-term models
print("\n[rivals]")
K = TH2.shape[1]
SUBS = [S for k in (1, 2) for S in itertools.combinations(range(K), k)]


def r2(th, y, S):
    cf, *_ = np.linalg.lstsq(th[:, S], y, rcond=None)
    return 1 - np.sum((th[:, S] @ cf - y) ** 2) / np.sum((y - y.mean()) ** 2)


R2 = np.array([[r2(TH2, DX[:, e], S) for e in (0, 1)] for S in SUBS])
for e, want in ((0, [((ih, ihl), 0.9251), ((0, il), 0.8443), ((0, ill), 0.7778), ((ihh, ihl), 0.753)]),
                (1, [((il, ihl), 0.8760), ((0, ih), 0.7753), ((0, ihh), 0.733), ((ih, ihh), 0.633)])):
    order = np.argsort(-R2[:, e], kind="stable")
    for rank, (S, val) in enumerate(want):
        truth(f"eq {e} rank {rank} is {S}", SUBS[order[rank]] == S)
        check(f"eq {e} rank {rank} R2", R2[order[rank], e], val, 0.5 * 10 ** -(len(str(val)) - 2))

# Leave-one-out
print("\n[loo]")


def mask(cf):
    return [int(sum(1 << j for j in np.flatnonzero(cf[e]))) for e in range(cf.shape[0])]


LOO = {}
for thr in (0.2, 0.3):
    rows = []
    for drop in range(n):
        k = np.arange(n) != drop
        rows.append(mask(ps.STLSQ(threshold=thr).fit(TH2[k], DX[k]).coef_))
    LOO[thr] = rows
    print(f"  {thr}", [Counter(r[e] for r in rows) for e in (0, 1)])
lvm = [(1 << ih) | (1 << ihl), (1 << il) | (1 << ihl)]
c02 = [Counter(r[e] for r in LOO[0.2]) for e in (0, 1)]
c03 = [Counter(r[e] for r in LOO[0.3]) for e in (0, 1)]
truth("LOO 0.2 H' 21", c02[0] == {lvm[0]: 21})
truth("LOO 0.2 L' 19/1/1", c02[1] == {lvm[1]: 19, (1 << 0) | (1 << il) | (1 << ihl) | (1 << ill): 1, 63: 1})
truth("LOO 0.3 H' 19 + empty 2", c03[0] == {lvm[0]: 19, 0: 2})
truth("LOO 0.3 L' 21", c03[1] == {lvm[1]: 21})
TOP2 = []
for drop in range(n):
    k = np.arange(n) != drop
    row = []
    for e in (0, 1):
        pairs = list(itertools.combinations(range(K), 2))
        best = max(pairs, key=lambda S: r2(TH2[k], DX[k, e], S))
        row.append(best)
    TOP2.append(row)
truth("top2 H' 21", all(r[0] == (ih, ihl) for r in TOP2))
truth("top2 L' 21", all(r[1] == (il, ihl) for r in TOP2))

# Equilibrium, forward run, period, errors
print("\n[forward]")
EQ = (c / dd, a / b)
check("H*", EQ[0], 35.51, 0.005)
check("L*", EQ[1], 21.93, 0.005)
m02 = sindy(U, t, 0.2)
SIM = m02.simulate(U[0], t) * s


def lvf(p):
    return lambda _, z: [p[0] * z[0] - p[1] * z[0] * z[1], -p[2] * z[1] + p[3] * z[0] * z[1]]


def period_of(p, x0):
    dt = 0.001
    sf = solve_ivp(lvf(p), (0, 200), x0, t_eval=np.arange(0, 200 + dt / 2, dt), rtol=1e-10, atol=1e-10).y[0]
    pk = [i for i in range(1, len(sf) - 1) if sf[i] > sf[i - 1] and sf[i] > sf[i + 1]]
    return np.diff(np.array(pk) * dt).mean()


def logrms(sim):
    return np.sqrt(np.mean((np.log(sim) - np.log(X)) ** 2, 0))


LH_PERIOD = period_of((a, b, c, dd), X[0])
LH_LOGRMS = logrms(SIM)
check("period", LH_PERIOD, 12.12, 0.005)
check("logRMS H", LH_LOGRMS[0], 0.865, 0.0005)
check("logRMS L", LH_LOGRMS[1], 1.034, 0.0005)
STAN = (0.545, 0.028, 0.803, 0.024)
STAN_X0 = (33.956, 5.933)
STAN_PERIOD = period_of(STAN, STAN_X0)
STAN_LOGRMS = logrms(solve_ivp(lvf(STAN), (0, 20), STAN_X0, t_eval=t, rtol=1e-9, atol=1e-9).y.T)
check("Stan period", STAN_PERIOD, 10.16, 0.005)
check("Stan logRMS H", STAN_LOGRMS[0], 0.225, 0.0005)
check("Stan logRMS L", STAN_LOGRMS[1], 0.223, 0.0005)


def data_peaks(y):
    above = y > y.mean()
    out, i = [], 0
    while i < len(y):
        if above[i]:
            j = i
            while j < len(y) and above[j]:
                j += 1
            out.append(int(years[i + int(np.argmax(y[i:j]))]))
            i = j
        else:
            i += 1
    return out


truth("hare peaks 1903 1913", data_peaks(X[:, 0]) == [1903, 1913])
truth("lynx peaks 1904 1915", data_peaks(X[:, 1]) == [1904, 1915])

# Trajectory refinement (refine.py)
print("\n[refine]")


def res(q):
    p, x0 = np.exp(q[:4]), np.exp(q[4:])
    r = solve_ivp(lvf(p), (0, 20), x0, t_eval=t, rtol=1e-8, atol=1e-8)
    return (np.log(r.y.T) - np.log(X)).ravel() if r.success else np.full(2 * n, 10.0)


r = least_squares(res, np.log([a, b, c, dd, *X[0]]))
RP, RX0 = np.exp(r.x[:4]), np.exp(r.x[4:])
R_PERIOD = period_of(RP, RX0)
R_LOGRMS = np.sqrt(np.mean(r.fun.reshape(n, 2) ** 2, 0))
print("  refined", RP.round(4), RX0.round(2), round(R_PERIOD, 3), R_LOGRMS.round(4))
for lbl, got, want in zip("abcd", RP, (0.5402, 0.0272, 0.7964, 0.0237)):
    check(f"refine {lbl}", got, want, 5e-5)
check("refine x0 H", RX0[0], 34.6, 0.05)
check("refine x0 L", RX0[1], 5.84, 0.005)
check("refine period", R_PERIOD, 10.29, 0.005)
check("refine logRMS H", R_LOGRMS[0], 0.218, 0.0005)
check("refine logRMS L", R_LOGRMS[1], 0.220, 0.0005)

# Non-uniform time: 1910 removed
keep = years != 1910
NT, NX = t[keep], X[keep]
NS = np.abs(NX).mean(0)
NU_ = NX / NS
NDX = np.asarray(FD._differentiate(NU_, NT))
NCOEF = sindy(NU_, NT, 0.2).coefficients()
print("\n[nonuniform] 0.2:", sup(NCOEF))


# ---- write outputs ----
def f64s(a):
    return "&[" + ", ".join(repr(float(v)) for v in np.asarray(a, dtype=float).ravel()) + "]"


def ints(a):
    return "&[" + ", ".join(str(int(v)) for v in np.asarray(a).ravel()) + "]"


def strs(a):
    return "&[" + ", ".join('"' + v + '"' for v in a) + "]"


L = [
    "// Generated by reference/ref.py from pysindy 2.0.0 (scikit-learn %s, numpy %s, scipy %s). Do not edit."
    % (sklearn.__version__, np.__version__, scipy.__version__),
    "// Lynx-hare: stan-dev/example-models (BSD-3), after MacLulich 1937 and Elton & Nicholson 1942.",
    "#![allow(dead_code)]",
    f"pub const LH_T: &[f64] = {f64s(t)};",
    f"pub const LH_X: &[f64] = {f64s(X)};",
    f"pub const LH_SCALE: &[f64] = {f64s(s)};",
    f"pub const LH_THETA2: &[f64] = {f64s(TH2)};",
    f"pub const LH_NAMES2: &[&str] = {strs(NAMES2)};",
    f"pub const LH_DX: &[f64] = {f64s(DX)};",
    f"pub const LH_THETA3: &[f64] = {f64s(TH3)};",
    f"pub const LH_NAMES3: &[&str] = {strs(NAMES3)};",
    f"pub const LH_TRIG: &[f64] = {f64s(TRIG)};",
    f"pub const LH_STLSQ_THR: &[f64] = {f64s(THR)};",
    f"pub const LH_STLSQ_COEF: &[f64] = {f64s([COEF[k] for k in THR])};",
    f"pub const LH3_STLSQ_THR: &[f64] = {f64s([0.1, 0.2, 0.3])};",
    f"pub const LH3_STLSQ_COEF: &[f64] = {f64s([COEF3[k] for k in (0.1, 0.2, 0.3)])};",
    f"pub const LHT_STLSQ_COEF: &[f64] = {f64s(COEFT)};",
    "/// Every 1- and 2-term subset: term indices (usize::MAX for none), then R2 for H' and L'.",
    "pub const LH_R2_TERMS: &[usize] = &[" + ", ".join(f"{S[0]}, {S[1] if len(S) > 1 else 'usize::MAX'}" for S in SUBS) + "];",
    f"pub const LH_R2: &[f64] = {f64s(R2)};",
    "/// Per dropped row, the STLSQ support bitmask per equation.",
    f"pub const LH_LOO_STLSQ_02: &[u32] = {ints(LOO[0.2])};",
    f"pub const LH_LOO_STLSQ_03: &[u32] = {ints(LOO[0.3])};",
    "/// Per dropped row, the best 2-term subset per equation (row, eq, 2).",
    f"pub const LH_LOO_TOP2: &[usize] = {ints(TOP2)};",
    f"pub const LH_EQ: &[f64] = {f64s(EQ)};",
    f"pub const LH_SIM: &[f64] = {f64s(SIM)};",
    f"pub const LH_PERIOD: f64 = {float(LH_PERIOD)!r};",
    f"pub const LH_LOGRMS: &[f64] = {f64s(LH_LOGRMS)};",
    f"pub const LH_STAN_P: &[f64] = {f64s(STAN)};",
    f"pub const LH_STAN_X0: &[f64] = {f64s(STAN_X0)};",
    f"pub const LH_STAN_PERIOD: f64 = {float(STAN_PERIOD)!r};",
    f"pub const LH_STAN_LOGRMS: &[f64] = {f64s(STAN_LOGRMS)};",
    f"pub const LH_REFINE_P: &[f64] = {f64s(RP)};",
    f"pub const LH_REFINE_X0: &[f64] = {f64s(RX0)};",
    f"pub const LH_REFINE_PERIOD: f64 = {float(R_PERIOD)!r};",
    f"pub const LH_REFINE_LOGRMS: &[f64] = {f64s(R_LOGRMS)};",
    f"pub const NU_T: &[f64] = {f64s(NT)};",
    f"pub const NU_X: &[f64] = {f64s(NX)};",
    f"pub const NU_SCALE: &[f64] = {f64s(NS)};",
    f"pub const NU_DX: &[f64] = {f64s(NDX)};",
    f"pub const NU_STLSQ_COEF_02: &[f64] = {f64s(NCOEF)};",
]
(ROOT / "src/testdata.rs").write_text("\n".join(L) + "\n")

ex = [
    "# Hudson's Bay Company lynx and snowshoe hare pelts, thousands per year, 1900-1920.",
    "# From stan-dev/example-models knitr/lotka-volterra/hudson-bay-lynx-hare.csv (BSD-3-Clause, see NOTICE.txt),",
    "# which took them from Howard's course notes (math.tamu.edu/~phoward/m442/modbasics.pdf),",
    "# after MacLulich (1937) and Elton & Nicholson (1942). Columns reordered to year, hare, lynx.",
    "year,hare,lynx",
] + [f"{int(y)},{h},{l}" for y, h, l in zip(years, d[:, 2], d[:, 1])]
(ROOT / "data/lynx-hare.csv").write_text("\n".join(ex) + "\n")

pysindy_lic = (Path(ps.__file__).parents[1] / "pysindy-2.0.0.dist-info").glob("**/LICENSE*")
pysindy_lic = next(iter(pysindy_lic), None)
pysindy_text = pysindy_lic.read_text() if pysindy_lic else ""
NOTICE = f"""laws: third-party notices
=========================

1. Hudson's Bay lynx-hare data (examples/lynx-hare.csv)

From stan-dev/example-models, knitr/lotka-volterra/hudson-bay-lynx-hare.csv, which
was taken from Howard's notes (http://www.math.tamu.edu/~phoward/m442/modbasics.pdf),
after MacLulich (1937) and Elton & Nicholson (1942). Columns reordered.

Copyright (c) 2017-2018, Trustees of Columbia University in New York.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

2. PySINDy (laws.wasm ports its STLSQ optimiser and finite differences)

https://github.com/dynamicslab/pysindy, version 2.0.0.

{pysindy_text.strip()}
"""
(ROOT / "THIRD-PARTY-NOTICES").write_text(NOTICE)
truth("PySINDy licence text found", "MIT License" in pysindy_text)

print("\nFAILS:", FAILS or "none")

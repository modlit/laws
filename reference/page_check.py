"""Checks the laws page in headless Chromium against a local server of public/.

Run: nice uv run --with playwright python reference/page_check.py [shots_dir]
"""

import http.server
import math
import re
import socketserver
import sys
import threading
from functools import partial
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

PUBLIC = Path(__file__).resolve().parents[3] / "public"
PORT = 0  # any free port; the shared machine runs other checks on fixed ones
FAILS = []
SHOTS = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


# Records the long polylines stroked on each canvas, so a plot that shows points and no curve fails.
CURVE_SPY = """
window.__curves = {};
const C = CanvasRenderingContext2D.prototype, begin = C.beginPath, line = C.lineTo, stroke = C.stroke, clear = C.clearRect;
C.clearRect = function (...a) { window.__curves[this.canvas.id] = []; return clear.apply(this, a); };
C.beginPath = function () { this.__n = 0; return begin.call(this); };
C.lineTo = function (x, y) { this.__n = (this.__n || 0) + 1; return line.call(this, x, y); };
C.stroke = function (...a) {
  if (this.__n >= 100) (window.__curves[this.canvas.id] ??= []).push(this.getLineDash().length ? 'dashed' : 'solid');
  return stroke.apply(this, a);
};
"""


def top_curves(pg, want):
    """Waits for the top plot to hold exactly the curves in `want`; returns what it ended up with."""
    try:
        pg.wait_for_function(
            "w => JSON.stringify([...(__curves.datacv || [])].sort()) === JSON.stringify(w)", arg=sorted(want), timeout=6000
        )
    except PlaywrightTimeout:
        pass
    return sorted(pg.evaluate("__curves.datacv || []"))


def serve():
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    handler = partial(Quiet, directory=str(PUBLIC))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


ONE_COL = "t,a\n" + "\n".join(f"{i},{1 + i % 3}" for i in range(20))
# A test input only (never shipped): a damped swing that crosses zero.
NEG = "t,angle,omega\n" + "\n".join(
    f"{i * 0.1:.1f},{math.exp(-0.05 * i * 0.1) * math.cos(2 * i * 0.1):.5f},{-2 * math.exp(-0.05 * i * 0.1) * math.sin(2 * i * 0.1):.5f}"
    for i in range(200)
)

# A test input only: a header that is HTML. It must show as text and never run.
EVIL_NAME = "<img src=x onerror=window.__pwned=1>"
EVIL = f"t,{EVIL_NAME},b\n" + "\n".join(f"{i},{2 + math.sin(0.3 * i):.5f},{2 + math.cos(0.3 * i):.5f}" for i in range(40))
# A test input only: a slowly growing spiral. Bounded over the data, it runs away later.
SPIRAL = "t,x,y\n" + "\n".join(
    f"{i * 0.1:.1f},{math.exp(0.25 * i * 0.1) * math.cos(i * 0.1):.6f},{math.exp(0.25 * i * 0.1) * math.sin(i * 0.1):.6f}"
    for i in range(101)
)


def txt(pg, sel):
    return pg.inner_text(sel)


def set_index_for(pg, thr):
    i = pg.evaluate(f"__laws.thresholds.findIndex(t => Math.abs(t - {thr}) < 1e-9)")
    pg.evaluate(f"__laws.setIndex({i})")
    pg.wait_for_function(f"__laws.sel && __laws.sel.index === {i}")


def main():
    httpd, port = serve()
    url = f"http://127.0.0.1:{port}/laws/"
    with sync_playwright() as p:
        b = p.chromium.launch()
        for width in (1400, 390):
            pg = b.new_page(viewport={"width": width, "height": 1000})
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            pg.add_init_script(CURVE_SPY)
            pg.goto(url)
            pg.wait_for_function("window.__laws && __laws.sel", timeout=30_000)
            pg.wait_for_load_state("networkidle")
            requests = []
            pg.on("request", lambda r: requests.append(r.url))

            both = ["solid", "solid", "dashed", "dashed"]
            got = top_curves(pg, both)
            check(got == sorted(both), f"[{width}] top plot draws the model's run and the fitted curve on load ({got})")
            check("fitted" in txt(pg, "#datalegend") if pg.locator("#datalegend").count() else False, f"[{width}] top plot's legend names the fitted curve")

            eqs = txt(pg, "#equations")
            for v in ("0.486", "0.0221", "0.708", "0.0199"):
                check(v in eqs, f"[{width}] equations show {v}")
            check(txt(pg, "#thrval") == "0.20", f"[{width}] slider at 0.20 ({txt(pg, '#thrval')})")
            check(pg.evaluate("__laws.thresholds[document.getElementById('slider').value]") == 0.2, f"[{width}] slider value is 0.2")

            if SHOTS and width == 1400:
                SHOTS.mkdir(parents=True, exist_ok=True)
                pg.screenshot(path=str(SHOTS / "laws-1400.png"), full_page=True)

            # Rivals and stability at the default.
            rows = pg.locator("#rivals table").first.locator("tbody tr")
            first = rows.first.inner_text()
            check(first.split("\t")[1].strip() == "H, H L" if "\t" in first else "H, H L" in first, f"[{width}] H' rival 1 is H, H L ({first!r})")
            check("0.925" in first, f"[{width}] H' rival 1 R² 0.925")
            check("21 of 21" in txt(pg, "#rivalfoot"), f"[{width}] rival footer 21 of 21 ({txt(pg, '#rivalfoot')!r})")
            stab = txt(pg, "#stability")
            check(re.search(r"[Hh]are[^\n]*21 of 21", stab) is not None, f"[{width}] stability hare 21 of 21")
            check(re.search(r"[Ll]ynx[^\n]*19 of 21", stab) is not None, f"[{width}] stability lynx 19 of 21")

            # Forward run.
            drift = txt(pg, "#drift")
            for v in ("12.1", "1903", "1913"):
                check(v in drift, f"[{width}] drift mentions {v}")
            check("log-RMS" in drift and "0.865" in drift and "1.03" in drift, f"[{width}] drift states log-RMS 0.865 and 1.03")
            check("grows by itself" in txt(pg, "#reading"), f"[{width}] reading says 'grows by itself'")
            check("35.5" in txt(pg, "#reading") and "34.1" in txt(pg, "#reading"), f"[{width}] equilibrium against the means")

            # Slider.
            set_index_for(pg, 0.05)
            n_terms = pg.evaluate("__laws.sel.terms.flat().length")
            check(n_terms > 4, f"[{width}] at 0.05 more than 4 terms ({n_terms})")
            check(txt(pg, "#thrval") == "0.05", f"[{width}] label 0.05")
            set_index_for(pg, 0.40)
            check("no terms" in txt(pg, "#equations").split("\n")[0], f"[{width}] at 0.40 hare has no terms ({txt(pg, '#equations')!r})")
            set_index_for(pg, 0.25)
            band = txt(pg, "#bandlabel")
            check(re.search(r"0\.19\b.*0\.32\b", band) is not None, f"[{width}] band label at 0.25: {band!r}")
            set_index_for(pg, 0.20)

            got = top_curves(pg, both)
            check(got == sorted(both), f"[{width}] top plot has both curves again after the slider moves ({got})")
            set_index_for(pg, 1.2)
            got = top_curves(pg, ["solid", "solid"])
            check("dashed" not in got, f"[{width}] no fitted curve is left over when every term is gone ({got})")
            set_index_for(pg, 0.20)

            # Refinement.
            pg.click("#refine")
            pg.wait_for_function("__laws.refined", timeout=30_000)
            rt = txt(pg, "#refineout")
            check("10.3" in rt, f"[{width}] refined period 10.3 ({rt!r})")
            check("not SINDy" in rt, f"[{width}] refined line labelled not SINDy")
            check("10.16" in rt, f"[{width}] Stan's period beside it")
            if SHOTS and width == 1400:
                pg.screenshot(path=str(SHOTS / "laws-1400-refined.png"), full_page=True)

            overflow = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            check(overflow <= 0, f"[{width}] no horizontal scroll ({overflow})")

            # Pasted input.
            pg.click("#datasrc summary")  # "Use your own data" opens the paste box
            pg.fill("#paste", ONE_COL)
            pg.click("#analyse")
            pg.wait_for_function("document.getElementById('status').textContent.includes('need 2 or 3 measured columns')")
            check(True, f"[{width}] one column says 'need 2 or 3 measured columns'")
            msgs = pg.evaluate("[...document.querySelectorAll('.msg')].filter(m => !m.hidden).map(m => m.textContent)")
            check(len(msgs) >= 2 and all("need 2 or 3" in m for m in msgs), f"[{width}] charts show the message, not a blank ({msgs})")
            pg.fill("#paste", NEG)
            pg.click("#analyse")
            pg.wait_for_function("__laws.sel && __laws.data && __laws.data.names[0] === 'angle'")
            check("relative RMS" in txt(pg, "#drift"), f"[{width}] negative values switch to relative RMS ({txt(pg, '#drift')[:120]!r})")
            check("relative RMS" in txt(pg, "#notes"), f"[{width}] parse note says so")
            if SHOTS and width == 390:
                pg.screenshot(path=str(SHOTS / "laws-390-neg.png"), full_page=True)

            # A header that is HTML stays text.
            pg.fill("#paste", EVIL)
            pg.click("#analyse")
            pg.wait_for_function("__laws.sel && __laws.data && __laws.data.names[1] === 'b'")
            pg.evaluate("__laws.setIndex(0)")
            pg.wait_for_function("__laws.sel && __laws.sel.index === 0")
            pg.wait_for_timeout(300)  # an injected image's onerror fires after its load fails
            check(pg.evaluate("window.__pwned") is None, f"[{width}] a header with HTML does not run")
            check(pg.locator("#rivals img, #stability img, #drift img, #reading img").count() == 0, f"[{width}] no element made from a header")
            check(EVIL_NAME in txt(pg, "#drift"), f"[{width}] the header shows as text")
            check(pg.locator("main img, main [onerror]").count() == 0, f"[{width}] nor anywhere else on the page")

            # A model that stays bounded over the data but runs away later.
            pg.fill("#paste", SPIRAL)
            pg.click("#analyse")
            pg.wait_for_function("__laws.sel && __laws.data && __laws.data.n === 101")
            sp = txt(pg, "#drift")
            check(pg.evaluate("__laws.sel.drift.long_end") == "blowup", f"[{width}] spiral: the long run blows up ({pg.evaluate('__laws.sel.drift.long_end')})")
            check("past the data" in sp and "runs away" in sp, f"[{width}] spiral: runaway after the data is stated ({sp[:200]!r})")
            check(re.search(r"Model cycle: \d", sp) is None, f"[{width}] spiral: no cycle length from a runaway run")

            # Back to the example.            # Back to the example.
            pg.click("#example")
            pg.wait_for_function("__laws.data && __laws.data.names[0] === 'hare' && __laws.sel")
            check("0.486" in txt(pg, "#equations"), f"[{width}] example reloads")
            check(requests == [], f"[{width}] no network request after load ({requests})")

            overflow = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            check(overflow <= 0, f"[{width}] no horizontal scroll at the end ({overflow})")
            if SHOTS and width == 390:
                pg.screenshot(path=str(SHOTS / "laws-390.png"), full_page=True)
            check(errors == [], f"[{width}] no page errors ({errors})")
            pg.close()
        b.close()
    httpd.shutdown()
    print("\nFAILS:", FAILS or "none")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

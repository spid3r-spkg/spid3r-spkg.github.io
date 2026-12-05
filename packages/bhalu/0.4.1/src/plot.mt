// plot.mt — statistical graphics for the `ml` package.
//
// Spid3r has no graphics runtime, no canvas and no font stack, so this module
// does the only thing that is portable: it emits **SVG as text**. Every chart is
// a string you can print, embed in a report, or write to a file with
// `save_svg`. A `Report` collects figures into one self-contained HTML page.
//
// Why SVG and not raster
//   SVG is vector, inspectable, diff-able and needs no encoder. A PNG writer
//   would mean implementing deflate and a rasteriser in the interpreter — slower
//   and less useful. The cost is that text is measured approximately (a fixed
//   advance per character), which is why long labels are rotated rather than
//   trusted to fit.
//
// Two APIs, one engine
//   Grammar (ggplot-shaped), for composing layers on shared scales:
//
//     let g = GG(x, y);
//     g.point().smooth().title("fit").save("fit.svg");
//
//     let g2 = GG(list(1.0, 2.0, 3.0), list(4.0, 5.0, 7.0));
//     g2.line().point().xlab("t").ylab("y");
//
//   Ready-made statistical figures, for the results a scientist actually plots:
//
//     plot_scatter(x, y)          plot_hist(x)          plot_box(list-of-samples)
//     plot_line(x, y)             plot_ecdf(x)          plot_violin(list-of-samples)
//     plot_bar(labels, values)    plot_qq(x)            plot_corr(X, names)
//     plot_heatmap(M)             plot_confusion(y, yhat)
//     plot_roc(y, scores)         plot_pr(y, scores)
//     plot_residuals(y, yhat)     plot_learning_curve(sizes, train, test)
//     plot_importance(names, v)   plot_waterfall(names, contributions, base, pred)
//     plot_pairplot(X, names)     plot_silhouette(X, labels)   plot_scree(ratio)
//
//   Terminal fallbacks for quick looks: `sparkline(values)`, `ascii_hist(values)`.
//
// Numbers
//   Coordinates go through `u.fmt_float(v, 2)`: Spid3r's `string(float)` prints
//   the full binary expansion (`0.9888999999999991`), which would make every SVG
//   attribute unreadable and every diff noisy.
//
// Catalogue
//   1. Canvas              an SVG element buffer with typed primitives
//   2. LinearScale         data -> pixel mapping, with nice ticks
//   3. Frame               plot rectangle, grid, axes, titles, legend
//   4. GG                  the layer grammar (point/line/bar/hist/box/violin/ecdf/smooth)
//   5. plot_*              ready-made statistical figures
//   6. Report              a self-contained HTML gallery
//   7. ascii_*             terminal fallbacks

import "landlord/lib" as ll;
import "utils" as u;
import "metrics" as met;

public const PLOT_VERSION = "0.1.0";
public const PLOT_FONT = "-apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

/// Option lookup with a default: `opt(o, "grid", true)`.
public fn opt(o, k: string, d) -> any {
    if o != null and o.has(k) {
        return o[k];
    }
    return d;
}

/// Boolean coercion for options that may arrive as bool, int or float.
public fn truthy(v) -> bool {
    if v == null {
        return false;
    }
    if v == true {
        return true;
    }
    if v == false {
        return false;
    }
    let t = type_of(v);
    if t == "int" {
        return int(v) != 0;
    }
    if t == "float" {
        return float(v) != 0.0;
    }
    return true;
}

/// Two-decimal coordinate string (no binary-expansion noise).
public fn f2(v: float) -> string {
    return u.fmt_float(v, 2);
}

/// Axis tick label: integer when the step is integral, else as many decimals as
/// the step needs (a step of 0.25 prints 0.25, never 0.2500000001).
public fn fmt_axis(v: float, step: float) -> string {
    if step <= 0.0 {
        return u.fmt_float(v, 2);
    }
    let nd = 0;
    if step < 1.0 {
        nd = int(ceil(-log10(step)));
        if nd < 0 {
            nd = 0;
        }
        if nd > 4 {
            nd = 4;
        }
    }
    return u.fmt_float(v, nd);
}

/// Estimated advance width of a label, in pixels. There are no font metrics in
/// this environment, so this is a character-count heuristic: 0.55 em, the same
/// constant the legend uses. It only has to be good enough to keep a label from
/// spilling past the frame.
fn text_w(s: string, size: float) -> float {
    return float(len(s)) * size * 0.55;
}

/// XML-escape text so labels cannot break the document.
public fn esc(s: string) -> string {
    let out = "";
    let i = 0;
    while i < len(s) {
        let ch = s[i];
        if ch == "&" {
            out = out + "&amp;";
        } else if ch == "<" {
            out = out + "&lt;";
        } else if ch == ">" {
            out = out + "&gt;";
        } else if ch == "\"" {
            out = out + "&quot;";
        } else if ch == "'" {
            out = out + "&#39;";
        } else {
            out = out + ch;
        }
        i += 1;
    }
    return out;
}

/// Coerce an NDArray, a list or a scalar into a flat list of floats.
public fn as_floats(v) -> list {
    let out = list();
    if v == null {
        return out;
    }
    if ll.is_array(v) {
        let d = v.data;
        let i = 0;
        while i < len(d) {
            out.push(float(d[i]));
            i += 1;
        }
        return out;
    }
    if type_of(v) == "list" {
        let i = 0;
        while i < len(v) {
            out.push(float(v[i]));
            i += 1;
        }
        return out;
    }
    out.push(float(v));
    return out;
}

/// Same, but labels may be strings: values are passed through untouched.
public fn as_items(v) -> list {
    let out = list();
    if v == null {
        return out;
    }
    if ll.is_array(v) {
        let d = v.data;
        let i = 0;
        while i < len(d) {
            out.push(d[i]);
            i += 1;
        }
        return out;
    }
    if type_of(v) == "list" {
        return u.copy_list_plain(v);
    }
    out.push(v);
    return out;
}

public fn min2(a: float, b: float) -> float {
    if a <= b {
        return a;
    }
    return b;
}

public fn max2(a: float, b: float) -> float {
    if a >= b {
        return a;
    }
    return b;
}

public fn lo_of(xs: list) -> float {
    if len(xs) == 0 {
        return 0.0;
    }
    let m = float(xs[0]);
    let i = 1;
    while i < len(xs) {
        let v = float(xs[i]);
        if v < m {
            m = v;
        }
        i += 1;
    }
    return m;
}

public fn hi_of(xs: list) -> float {
    if len(xs) == 0 {
        return 0.0;
    }
    let m = float(xs[0]);
    let i = 1;
    while i < len(xs) {
        let v = float(xs[i]);
        if v > m {
            m = v;
        }
        i += 1;
    }
    return m;
}

/// Category palette (Tableau 10). Cycles when there are more series than colours.
public fn palette() -> list {
    return list("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2",
                "#eeca3b", "#b279a2", "#ff9da6", "#9d755d", "#bab0ac");
}

public fn palette_color(i: int) -> string {
    let p = palette();
    return p[i % len(p)];
}

// --- colour arithmetic (heatmaps need interpolation) -----------------------

fn hex_digit(ch: string) -> int {
    if ch >= "0" and ch <= "9" {
        return int(ord(ch) - ord("0"));
    }
    if ch >= "a" and ch <= "f" {
        return int(ord(ch) - ord("a")) + 10;
    }
    if ch >= "A" and ch <= "F" {
        return int(ord(ch) - ord("A")) + 10;
    }
    return 0;
}

fn hex_pair(s: string, i: int) -> int {
    return hex_digit(s[i]) * 16 + hex_digit(s[i + 1]);
}

fn hex_byte(v: int) -> string {
    let digits = "0123456789abcdef";
    let hi = v / 16;
    let lo = v % 16;
    if hi > 15 {
        hi = 15;
    }
    if lo > 15 {
        lo = 15;
    }
    return digits[hi] + digits[lo];
}

/// "#rrggbb" -> list(r, g, b) as ints.
public fn hex_rgb(s: string) -> list {
    if len(s) < 7 {
        return list(0, 0, 0);
    }
    return list(hex_pair(s, 1), hex_pair(s, 3), hex_pair(s, 5));
}

public fn rgb_hex(r: int, g: int, b: int) -> string {
    return "#" + hex_byte(r) + hex_byte(g) + hex_byte(b);
}

/// Linear RGB blend, `t` in [0, 1].
public fn mix_color(c1: string, c2: string, t: float) -> string {
    let a = hex_rgb(c1);
    let b = hex_rgb(c2);
    let tt = t;
    if tt < 0.0 {
        tt = 0.0;
    }
    if tt > 1.0 {
        tt = 1.0;
    }
    let r = int(float(a[0]) + (float(b[0]) - float(a[0])) * tt + 0.5);
    let g = int(float(a[1]) + (float(b[1]) - float(a[1])) * tt + 0.5);
    let bb = int(float(a[2]) + (float(b[2]) - float(a[2])) * tt + 0.5);
    return rgb_hex(r, g, bb);
}

/// Sequential ramp for heatmaps: light -> mid -> dark.
public fn seq_color(t: float) -> string {
    if t < 0.5 {
        return mix_color("#eef4fb", "#6aa3d5", t * 2.0);
    }
    return mix_color("#6aa3d5", "#123f6d", (t - 0.5) * 2.0);
}

/// Diverging ramp: negative -> neutral -> positive.
public fn div_color(t: float) -> string {
    if t < 0.5 {
        return mix_color("#b2182b", "#f7f7f7", t * 2.0);
    }
    return mix_color("#f7f7f7", "#2166ac", (t - 0.5) * 2.0);
}

/// Readable text colour for a filled cell.
public fn ink_on(fill: string) -> string {
    let c = hex_rgb(fill);
    let lum = 0.2126 * float(c[0]) + 0.7152 * float(c[1]) + 0.0722 * float(c[2]);
    if lum < 140.0 {
        return "#ffffff";
    }
    return "#1c2733";
}

// ---------------------------------------------------------------------------
// 1. Canvas
// ---------------------------------------------------------------------------

/// An SVG element buffer. Every primitive appends one element and returns `self`,
/// so calls can be chained.
public class Canvas {
    public let w: int;
    public let h: int;
    public let parts: list;

    fn new(w: int, h: int) {
        self.w = w;
        self.h = h;
        self.parts = list();
    }

    public fn raw(self, s: string) -> any {
        self.parts.push(s);
        return self;
    }

    public fn rect(self, x: float, y: float, w: float, h: float, fill: string,
                   stroke: string = "none", sw: float = 0.0, op: float = 1.0) -> any {
        let ww = w;
        let hh = h;
        if ww < 0.0 {
            x = x + ww;
            ww = -ww;
        }
        if hh < 0.0 {
            y = y + hh;
            hh = -hh;
        }
        let s = "<rect x=\"" + f2(x) + "\" y=\"" + f2(y) +
                "\" width=\"" + f2(ww) + "\" height=\"" + f2(hh) +
                "\" fill=\"" + fill + "\"";
        if stroke != "none" {
            s = s + " stroke=\"" + stroke + "\" stroke-width=\"" + f2(sw) + "\"";
        }
        if op < 1.0 {
            s = s + " fill-opacity=\"" + f2(op) + "\"";
        }
        self.parts.push(s + "/>");
        return self;
    }

    public fn line(self, x1: float, y1: float, x2: float, y2: float, stroke: string,
                   sw: float = 1.0, dash: string = "", op: float = 1.0) -> any {
        let s = "<line x1=\"" + f2(x1) + "\" y1=\"" + f2(y1) +
                "\" x2=\"" + f2(x2) + "\" y2=\"" + f2(y2) +
                "\" stroke=\"" + stroke + "\" stroke-width=\"" + f2(sw) + "\"";
        if dash != "" {
            s = s + " stroke-dasharray=\"" + dash + "\"";
        }
        if op < 1.0 {
            s = s + " stroke-opacity=\"" + f2(op) + "\"";
        }
        self.parts.push(s + "/>");
        return self;
    }

    public fn circle(self, cx: float, cy: float, r: float, fill: string,
                     stroke: string = "none", sw: float = 0.0, op: float = 1.0) -> any {
        let s = "<circle cx=\"" + f2(cx) + "\" cy=\"" + f2(cy) +
                "\" r=\"" + f2(r) + "\" fill=\"" + fill + "\"";
        if stroke != "none" {
            s = s + " stroke=\"" + stroke + "\" stroke-width=\"" + f2(sw) + "\"";
        }
        if op < 1.0 {
            s = s + " fill-opacity=\"" + f2(op) + "\"";
        }
        self.parts.push(s + "/>");
        return self;
    }

    public fn polyline(self, pts: list, stroke: string, sw: float = 1.5,
                       dash: string = "", op: float = 1.0) -> any {
        let s = "<polyline points=\"" + pts_str(pts) + "\" fill=\"none\" stroke=\"" +
                stroke + "\" stroke-width=\"" + f2(sw) + "\" stroke-linejoin=\"round\"";
        if dash != "" {
            s = s + " stroke-dasharray=\"" + dash + "\"";
        }
        if op < 1.0 {
            s = s + " stroke-opacity=\"" + f2(op) + "\"";
        }
        self.parts.push(s + "/>");
        return self;
    }

    public fn polygon(self, pts: list, fill: string, stroke: string = "none",
                      sw: float = 0.0, op: float = 1.0) -> any {
        let s = "<polygon points=\"" + pts_str(pts) + "\" fill=\"" + fill + "\"";
        if stroke != "none" {
            s = s + " stroke=\"" + stroke + "\" stroke-width=\"" + f2(sw) + "\"";
        }
        if op < 1.0 {
            s = s + " fill-opacity=\"" + f2(op) + "\"";
        }
        self.parts.push(s + "/>");
        return self;
    }

    public fn text(self, x: float, y: float, s: string, size: float = 11.0,
                   anchor: string = "start", fill: string = "#1c2733",
                   weight: string = "normal", rotate: float = 0.0) -> any {
        let el = "<text x=\"" + f2(x) + "\" y=\"" + f2(y) + "\" font-size=\"" +
                 f2(size) + "\" fill=\"" + fill + "\" text-anchor=\"" + anchor + "\"";
        if weight != "normal" {
            el = el + " font-weight=\"" + weight + "\"";
        }
        if rotate != 0.0 {
            el = el + " transform=\"rotate(" + f2(rotate) + " " + f2(x) + " " + f2(y) + ")\"";
        }
        self.parts.push(el + ">" + esc(s) + "</text>");
        return self;
    }

    public fn render(self) -> string {
        let head = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" + string(self.w) +
                   "\" height=\"" + string(self.h) + "\" viewBox=\"0 0 " + string(self.w) +
                   " " + string(self.h) + "\" font-family=\"" + PLOT_FONT + "\">";
        let out = head;
        let i = 0;
        while i < len(self.parts) {
            out = out + self.parts[i];
            i += 1;
        }
        return out + "</svg>";
    }
}

/// Flat [x0, y0, x1, y1, ...] -> "x0,y0 x1,y1 ...".
fn pts_str(pts: list) -> string {
    let out = "";
    let i = 0;
    while i + 1 < len(pts) {
        if i > 0 {
            out = out + " ";
        }
        out = out + f2(float(pts[i])) + "," + f2(float(pts[i + 1]));
        i += 2;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 2. LinearScale and nice ticks
// ---------------------------------------------------------------------------

fn nice_num(x: float, round_up: bool) -> float {
    let exp = floor(log10(x));
    let f = x / pow(10.0, exp);
    let nf = 0.0;
    if round_up {
        if f <= 1.0 {
            nf = 1.0;
        } else if f <= 2.0 {
            nf = 2.0;
        } else if f <= 5.0 {
            nf = 5.0;
        } else {
            nf = 10.0;
        }
    } else {
        if f < 1.5 {
            nf = 1.0;
        } else if f < 3.0 {
            nf = 2.0;
        } else if f < 7.0 {
            nf = 5.0;
        } else {
            nf = 10.0;
        }
    }
    return nf * pow(10.0, exp);
}

/// Tick positions covering [lo, hi], roughly `n` of them, on 1/2/5 boundaries.
public fn nice_ticks(lo: float, hi: float, n: int) -> list {
    if hi <= lo {
        hi = lo + 1.0;
    }
    if n < 2 {
        n = 2;
    }
    let span = nice_num(hi - lo, false);
    let step = nice_num(span / float(n - 1), true);
    let start = floor(lo / step) * step;
    let out = list();
    let v = start;
    let guard = 0;
    while v <= hi + step * 0.5 and guard < 200 {
        if v >= lo - step * 0.5 {
            out.push(v);
        }
        v = v + step;
        guard += 1;
    }
    if len(out) < 2 {
        out = list(lo, hi);
    }
    return out;
}

/// Linear mapping between a data range and a pixel range.
public class LinearScale {
    public let d0: float;
    public let d1: float;
    public let r0: float;
    public let r1: float;

    fn new(d0: float, d1: float, r0: float, r1: float) {
        self.d0 = d0;
        self.d1 = d1;
        self.r0 = r0;
        self.r1 = r1;
    }

    public fn map(self, v: float) -> float {
        if self.d1 == self.d0 {
            return (self.r0 + self.r1) * 0.5;
        }
        return self.r0 + (v - self.d0) / (self.d1 - self.d0) * (self.r1 - self.r0);
    }

    public fn invert(self, p: float) -> float {
        if self.r1 == self.r0 {
            return self.d0;
        }
        return self.d0 + (p - self.r0) / (self.r1 - self.r0) * (self.d1 - self.d0);
    }

    public fn ticks(self, n: int) -> list {
        return nice_ticks(self.d0, self.d1, n);
    }
}

// ---------------------------------------------------------------------------
// 3. Frame
// ---------------------------------------------------------------------------

/// The plot rectangle plus everything that is not data: background, grid, axes,
/// tick labels, titles and legend. Layers draw between `new` and `finish`.
public class Frame {
    public let c: Canvas;
    public let x: LinearScale;
    public let y: LinearScale;
    public let px: float;
    public let py: float;
    public let pw: float;
    public let ph: float;
    public let o: map;

    fn new(w: int, h: int, xdom: list, ydom: list, o: map) {
        self.o = o;
        self.c = Canvas(w, h);
        let ml = float(opt(o, "margin_left", 68));
        let mr = float(opt(o, "margin_right", 24));
        let mt = float(opt(o, "margin_top", 48));
        let mb = float(opt(o, "margin_bottom", 56));
        let ox = float(opt(o, "offset_x", 0));
        let oy = float(opt(o, "offset_y", 0));
        self.px = ox + ml;
        self.py = oy + mt;
        self.pw = float(w) - ml - mr;
        self.ph = float(h) - mt - mb;
        self.x = LinearScale(float(xdom[0]), float(xdom[1]), self.px, self.px + self.pw);
        self.y = LinearScale(float(ydom[0]), float(ydom[1]), self.py + self.ph, self.py);
        if truthy(opt(o, "background", true)) {
            self.c.rect(0.0, 0.0, float(w), float(h), string(opt(o, "bg", "#ffffff")));
        }
        if truthy(opt(o, "grid", true)) {
            self.grid();
        }
    }

    public fn grid(self) -> any {
        let col = string(opt(self.o, "grid_color", "#e9edf2"));
        let xt = self.x.ticks(int(opt(self.o, "n_xticks", 6)));
        let i = 0;
        while i < len(xt) {
            let px = self.x.map(float(xt[i]));
            // nice_ticks rounds outward, so a tick can fall outside the padded
            // domain; drawing it would put a gridline beyond the panel.
            if px >= self.px - 0.5 and px <= self.px + self.pw + 0.5 {
                self.c.line(px, self.py, px, self.py + self.ph, col, 1.0);
            }
            i += 1;
        }
        let yt = self.y.ticks(int(opt(self.o, "n_yticks", 6)));
        let j = 0;
        while j < len(yt) {
            let py = self.y.map(float(yt[j]));
            if py >= self.py - 0.5 and py <= self.py + self.ph + 0.5 {
                self.c.line(self.px, py, self.px + self.pw, py, col, 1.0);
            }
            j += 1;
        }
        return self;
    }

    public fn axes(self) -> any {
        let ink = string(opt(self.o, "ink", "#2b3945"));
        let mute = string(opt(self.o, "mute", "#6b7a88"));
        self.c.line(self.px, self.py + self.ph, self.px + self.pw, self.py + self.ph, ink, 1.2);
        self.c.line(self.px, self.py, self.px, self.py + self.ph, ink, 1.2);

        let labels = opt(self.o, "xticklabels", null);
        let xt = self.x.ticks(int(opt(self.o, "n_xticks", 6)));
        if labels != null {
            xt = list();
            let k = 0;
            while k < len(labels) {
                xt.push(float(k));
                k += 1;
            }
        }
        let step = 1.0;
        if len(xt) > 1 {
            step = abs(float(xt[1]) - float(xt[0]));
        }
        let rot = 0.0;
        let n = len(xt);
        if labels != null and n > 6 {
            rot = -38.0;
        }
        let i = 0;
        while i < n {
            let v = float(xt[i]);
            let px = self.x.map(v);
            if px >= self.px - 0.5 and px <= self.px + self.pw + 0.5 {
                self.c.line(px, self.py + self.ph, px, self.py + self.ph + 4.0, ink, 1.0);
                let txt = fmt_axis(v, step);
                if labels != null {
                    txt = string(labels[i]);
                }
                if rot != 0.0 {
                    self.c.text(px + 3.0, self.py + self.ph + 15.0, txt, 9.5, "end", mute, "normal", rot);
                } else {
                    // A tick that sits on the frame edge would otherwise be
                    // centred on it and spill into the y-tick labels (or off
                    // the canvas). Re-anchor the first and last labels inward.
                    let half = text_w(txt, 9.5) * 0.5;
                    let anch = "middle";
                    if px - half < self.px - 1.0 {
                        anch = "start";
                    } else if px + half > self.px + self.pw + 1.0 {
                        anch = "end";
                    }
                    self.c.text(px, self.py + self.ph + 16.0, txt, 9.5, anch, mute);
                }
            }
            i += 1;
        }

        let yt = self.y.ticks(int(opt(self.o, "n_yticks", 6)));
        let ystep = 1.0;
        if len(yt) > 1 {
            ystep = abs(float(yt[1]) - float(yt[0]));
        }
        let j = 0;
        while j < len(yt) {
            let v = float(yt[j]);
            let py = self.y.map(v);
            if py >= self.py - 0.5 and py <= self.py + self.ph + 0.5 {
                self.c.line(self.px - 4.0, py, self.px, py, ink, 1.0);
                self.c.text(self.px - 8.0, py + 3.5, fmt_axis(v, ystep), 9.5, "end", mute);
            }
            j += 1;
        }

        let xlab = string(opt(self.o, "xlab", ""));
        if xlab != "" {
            let ypos = self.py + self.ph + 42.0;
            if rot != 0.0 {
                ypos = self.py + self.ph + 46.0;
            }
            self.c.text(self.px + self.pw * 0.5, ypos, xlab, 11.0, "middle", ink);
        }
        let ylab = string(opt(self.o, "ylab", ""));
        if ylab != "" {
            let cx = self.px - 48.0;
            let cy = self.py + self.ph * 0.5;
            self.c.text(cx, cy, ylab, 11.0, "middle", ink, "normal", -90.0);
        }
        return self;
    }

    public fn titles(self) -> any {
        let ox = float(opt(self.o, "offset_x", 0));
        let oy = float(opt(self.o, "offset_y", 0));
        let title = string(opt(self.o, "title", ""));
        if title != "" {
            self.c.text(ox + 18.0, oy + 26.0, title, 14.5, "start", "#16212b", "600");
        }
        let sub = string(opt(self.o, "subtitle", ""));
        if sub != "" {
            self.c.text(ox + 18.0, oy + 41.0, sub, 10.5, "start", "#6b7a88");
        }
        return self;
    }

    /// Legend in the top-right of the plot area: `list(map("label", …, "color", …))`.
    public fn legend(self, items: list) -> any {
        let n = len(items);
        if n == 0 {
            return self;
        }
        let wmax = 40.0;
        let i = 0;
        while i < n {
            let w = float(len(string(items[i]["label"]))) * 5.4 + 18.0;
            if w > wmax {
                wmax = w;
            }
            i += 1;
        }
        if wmax > self.pw * 0.55 {
            wmax = self.pw * 0.55;
        }
        let bh = 15.0 * float(n) + 8.0;
        let bx = self.px + self.pw - wmax - 8.0;
        let by = self.py + 6.0;
        self.c.rect(bx, by, wmax + 8.0, bh, "#ffffff", "#e3e6ea", 1.0, 0.93);
        let j = 0;
        while j < n {
            let cy = by + 13.0 + 15.0 * float(j);
            self.c.circle(bx + 9.0, cy - 3.0, 3.4, string(items[j]["color"]), "none", 0.0, 1.0);
            self.c.text(bx + 17.0, cy, string(items[j]["label"]), 9.8, "start", "#33414e");
            j += 1;
        }
        return self;
    }

    public fn finish(self, legend_items: list) -> string {
        self.axes();
        self.titles();
        if legend_items != null and len(legend_items) > 0 {
            self.legend(legend_items);
        }
        return self.c.render();
    }
}

// ---------------------------------------------------------------------------
// 4. Layer renderers (used by GG)
// ---------------------------------------------------------------------------

fn draw_points(fr, xs: list, ys: list, o) {
    let col = string(opt(o, "color", "#4c78a8"));
    let r = float(opt(o, "size", 3.2));
    let op = float(opt(o, "alpha", 0.85));
    let groups = as_items(opt(o, "groups", null));
    let i = 0;
    while i < len(xs) and i < len(ys) {
        let c = col;
        if i < len(groups) {
            let gi = int(float(groups[i]));
            c = palette_color(gi);
        }
        fr.c.circle(fr.x.map(float(xs[i])), fr.y.map(float(ys[i])), r, c, "none", 0.0, op);
        i += 1;
    }
}

fn draw_path(fr, xs: list, ys: list, o) {
    let col = string(opt(o, "color", "#4c78a8"));
    let sw = float(opt(o, "width", 1.8));
    let dash = string(opt(o, "dash", ""));
    let op = float(opt(o, "alpha", 1.0));
    let pts = list();
    let i = 0;
    while i < len(xs) and i < len(ys) {
        pts.push(fr.x.map(float(xs[i])));
        pts.push(fr.y.map(float(ys[i])));
        i += 1;
    }
    if len(pts) >= 4 {
        fr.c.polyline(pts, col, sw, dash, op);
    }
}

fn draw_bars(fr, xs: list, ys: list, o) {
    let col = string(opt(o, "color", "#4c78a8"));
    let frac = float(opt(o, "width_frac", 0.72));
    let op = float(opt(o, "alpha", 0.95));
    let base = float(opt(o, "baseline", 0.0));
    let y0 = fr.y.map(base);
    let i = 0;
    while i < len(xs) and i < len(ys) {
        let cx = fr.x.map(float(xs[i]));
        let half = fr.pw / float(max2(1.0, float(len(xs)))) * frac * 0.5;
        let yv = fr.y.map(float(ys[i]));
        fr.c.rect(cx - half, yv, half * 2.0, y0 - yv, col, "none", 0.0, op);
        i += 1;
    }
}

fn hist_counts(xs: list, bins: int, lo: float, hi: float) -> map {
    let n = bins;
    if n < 1 {
        n = 10;
    }
    let width = (hi - lo) / float(n);
    if width <= 0.0 {
        width = 1.0;
    }
    let counts = list();
    let i = 0;
    while i < n {
        counts.push(0.0);
        i += 1;
    }
    let j = 0;
    while j < len(xs) {
        let v = float(xs[j]);
        let b = int(floor((v - lo) / width));
        if b < 0 {
            b = 0;
        }
        if b >= n {
            b = n - 1;
        }
        counts[b] = float(counts[b]) + 1.0;
        j += 1;
    }
    return map("counts", counts, "width", width, "lo", lo, "hi", hi);
}

fn draw_hist(fr, xs: list, o) {
    let col = string(opt(o, "color", "#4c78a8"));
    let op = float(opt(o, "alpha", 0.85));
    let bins = int(opt(o, "bins", 20));
    // Bin over the raw data range, not the padded panel range: `domains()`
    // computes the y limit from a histogram over the raw range, and a wider
    // range gives wider bins, so binning over the padded range here made the
    // bars (and the density curve scaled to them) overshoot the y limit.
    let lo = float(opt(o, "lo", lo_of(xs)));
    let hi = float(opt(o, "hi", hi_of(xs)));
    let hc = hist_counts(xs, bins, lo, hi);
    let counts = hc["counts"];
    let width = float(hc["width"]);
    let i = 0;
    while i < len(counts) {
        let x0 = fr.x.map(lo + width * float(i));
        let x1 = fr.x.map(lo + width * float(i + 1));
        let y0 = fr.y.map(0.0);
        let y1 = fr.y.map(float(counts[i]));
        fr.c.rect(x0, y1, x1 - x0 - 0.6, y0 - y1, col, "none", 0.0, op);
        i += 1;
    }
    if truthy(opt(o, "density", false)) {
        let grid = list();
        let g = 0;
        while g <= 120 {
            grid.push(lo + (hi - lo) * float(g) / 120.0);
            g += 1;
        }
        let dens = kde_list(xs, grid, 0.0);
        let peak = hi_of(dens);
        if peak > 0.0 {
            let pts = list();
            let k = 0;
            while k < len(grid) {
                let hgt = float(dens[k]) / peak * float(hi_of(counts));
                pts.push(fr.x.map(float(grid[k])));
                pts.push(fr.y.map(hgt));
                k += 1;
            }
            fr.c.polyline(pts, "#2b3945", 1.6, "", 0.9);
        }
    }
}

/// Gaussian kernel density on a grid; bandwidth 0 means Silverman's rule.
public fn kde_list(xs: list, grid: list, bandwidth: float) -> list {
    let n = len(xs);
    let out = list();
    if n == 0 {
        let i = 0;
        while i < len(grid) {
            out.push(0.0);
            i += 1;
        }
        return out;
    }
    let mean = 0.0;
    let i = 0;
    while i < n {
        mean += float(xs[i]);
        i += 1;
    }
    mean = mean / float(n);
    let var = 0.0;
    i = 0;
    while i < n {
        let d = float(xs[i]) - mean;
        var += d * d;
        i += 1;
    }
    var = u.safe_div(var, float(max2(1.0, float(n) - 1.0)));
    let sd = sqrt(var);
    let h = bandwidth;
    if h <= 0.0 {
        h = 1.06 * sd * pow(float(n), -0.2);
    }
    if h <= 0.0 {
        h = 1.0;
    }
    let g = 0;
    while g < len(grid) {
        let x = float(grid[g]);
        let s = 0.0;
        let j = 0;
        while j < n {
            let z = (x - float(xs[j])) / h;
            s += exp(-0.5 * z * z);
            j += 1;
        }
        out.push(u.safe_div(s, float(n) * h * sqrt(2.0 * 3.141592653589793)));
        g += 1;
    }
    return out;
}

/// Five-number summary plus the 1.5·IQR whisker rule.
public fn box_stats(xs: list) -> map {
    let s = u.sort_floats(xs);
    let n = len(s);
    if n == 0 {
        return map("q1", 0.0, "med", 0.0, "q3", 0.0, "lo", 0.0, "hi", 0.0,
                   "outliers", list(), "n", 0);
    }
    let q1 = quantile_sorted_list(s, 0.25);
    let med = quantile_sorted_list(s, 0.5);
    let q3 = quantile_sorted_list(s, 0.75);
    let iqr = q3 - q1;
    let fence_lo = q1 - 1.5 * iqr;
    let fence_hi = q3 + 1.5 * iqr;
    let lo = float(s[0]);
    let hi = float(s[n - 1]);
    let inside = list();
    let out = list();
    let i = 0;
    while i < n {
        let v = float(s[i]);
        if v < fence_lo or v > fence_hi {
            out.push(v);
        } else {
            inside.push(v);
        }
        i += 1;
    }
    if len(inside) > 0 {
        lo = lo_of(inside);
        hi = hi_of(inside);
    }
    return map("q1", q1, "med", med, "q3", q3, "lo", lo, "hi", hi,
               "outliers", out, "n", n);
}

/// Quantile of an already-sorted list (linear interpolation).
public fn quantile_sorted_list(s: list, q: float) -> float {
    let n = len(s);
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return float(s[0]);
    }
    let pos = q * float(n - 1);
    let lo = int(floor(pos));
    let hi = lo + 1;
    if hi >= n {
        return float(s[n - 1]);
    }
    let frac = pos - float(lo);
    return float(s[lo]) + (float(s[hi]) - float(s[lo])) * frac;
}

fn draw_box_one(fr, xs: list, cx_data: float, o) {
    let col = string(opt(o, "color", "#4c78a8"));
    let st = box_stats(xs);
    let cx = fr.x.map(cx_data);
    let half = fr.pw * 0.09;
    if half > 34.0 {
        half = 34.0;
    }
    if half < 8.0 {
        half = 8.0;
    }
    let ylo = fr.y.map(float(st["lo"]));
    let yhi = fr.y.map(float(st["hi"]));
    let yq1 = fr.y.map(float(st["q1"]));
    let yq3 = fr.y.map(float(st["q3"]));
    let ymed = fr.y.map(float(st["med"]));
    fr.c.line(cx, ylo, cx, yhi, col, 1.2);
    fr.c.line(cx - half * 0.4, ylo, cx + half * 0.4, ylo, col, 1.2);
    fr.c.line(cx - half * 0.4, yhi, cx + half * 0.4, yhi, col, 1.2);
    fr.c.rect(cx - half, yq3, half * 2.0, yq1 - yq3, col, "#1c2733", 1.0, 0.35);
    fr.c.line(cx - half, ymed, cx + half, ymed, "#1c2733", 1.8);
    let outs = st["outliers"];
    let i = 0;
    while i < len(outs) {
        fr.c.circle(cx, fr.y.map(float(outs[i])), 2.4, "none", col, 1.0, 0.9);
        i += 1;
    }
}

fn draw_violin_one(fr, xs: list, cx_data: float, o) {
    let col = string(opt(o, "color", "#4c78a8"));
    let lo = fr.y.d0;
    let hi = fr.y.d1;
    let grid = list();
    let g = 0;
    while g <= 60 {
        grid.push(lo + (hi - lo) * float(g) / 60.0);
        g += 1;
    }
    let dens = kde_list(xs, grid, 0.0);
    let peak = hi_of(dens);
    if peak <= 0.0 {
        return;
    }
    let cx = fr.x.map(cx_data);
    let half = fr.pw * 0.11;
    if half > 40.0 {
        half = 40.0;
    }
    let left = list();
    let right = list();
    let i = 0;
    while i < len(grid) {
        let py = fr.y.map(float(grid[i]));
        let w = float(dens[i]) / peak * half;
        left.push(cx - w);
        left.push(py);
        i += 1;
    }
    i = len(grid) - 1;
    while i >= 0 {
        let py = fr.y.map(float(grid[i]));
        let w = float(dens[i]) / peak * half;
        right.push(cx + w);
        right.push(py);
        i -= 1;
    }
    let pts = list();
    i = 0;
    while i < len(left) {
        pts.push(left[i]);
        i += 1;
    }
    i = 0;
    while i < len(right) {
        pts.push(right[i]);
        i += 1;
    }
    fr.c.polygon(pts, col, "#1c2733", 1.0, 0.32);
    let st = box_stats(xs);
    fr.c.line(cx, fr.y.map(float(st["lo"])), cx, fr.y.map(float(st["hi"])), "#1c2733", 1.0, "3,3");
    fr.c.circle(cx, fr.y.map(float(st["med"])), 2.6, "#1c2733", "none", 0.0, 1.0);
}

fn draw_ecdf(fr, xs: list, o) {
    let col = string(opt(o, "color", "#4c78a8"));
    let s = u.sort_floats(xs);
    let n = len(s);
    if n == 0 {
        return;
    }
    let pts = list();
    pts.push(fr.x.map(float(s[0])));
    pts.push(fr.y.map(0.0));
    let i = 0;
    while i < n {
        let x = fr.x.map(float(s[i]));
        let y = fr.y.map(float(i + 1) / float(n));
        pts.push(x);
        pts.push(y);
        if i + 1 < n {
            pts.push(fr.x.map(float(s[i + 1])));
            pts.push(y);
        }
        i += 1;
    }
    fr.c.polyline(pts, col, 1.8, "", 1.0);
}

fn draw_smooth(fr, xs: list, ys: list, o) {
    let col = string(opt(o, "color", "#e45756"));
    let fit = ols_fit(xs, ys);
    if fit == null {
        return;
    }
    let x0 = fr.x.d0;
    let x1 = fr.x.d1;
    let y0 = float(fit["a"]) + float(fit["b"]) * x0;
    let y1 = float(fit["a"]) + float(fit["b"]) * x1;
    fr.c.line(fr.x.map(x0), fr.y.map(y0), fr.x.map(x1), fr.y.map(y1), col, 2.0, "", 0.95);
}

/// Ordinary least squares: returns map("a" intercept, "b" slope, "r2").
public fn ols_fit(xs: list, ys: list) -> any {
    let n = len(xs);
    if n < 2 or len(ys) < 2 {
        return null;
    }
    let sx = 0.0;
    let sy = 0.0;
    let i = 0;
    while i < n {
        sx += float(xs[i]);
        sy += float(ys[i]);
        i += 1;
    }
    let mx = sx / float(n);
    let my = sy / float(n);
    let sxx = 0.0;
    let sxy = 0.0;
    let syy = 0.0;
    i = 0;
    while i < n {
        let dx = float(xs[i]) - mx;
        let dy = float(ys[i]) - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        i += 1;
    }
    if sxx <= 0.0 {
        return null;
    }
    let b = sxy / sxx;
    let a = my - b * mx;
    let r2 = u.safe_div(sxy * sxy, sxx * syy);
    return map("a", a, "b", b, "r2", r2);
}

// ---------------------------------------------------------------------------
// 5. GG — the layer grammar
// ---------------------------------------------------------------------------

/// A ggplot-shaped builder: layers accumulate, scales are computed once from all
/// of them, and `svg()` renders. Methods return `self`, so calls chain.
public class GG {
    public let layers: list;
    public let x_data: list;
    public let y_data: list;
    public let o: map;

    fn new(x = null, y = null) {
        self.layers = list();
        self.x_data = as_floats(x);
        self.y_data = as_floats(y);
        self.o = map("title", "", "subtitle", "", "xlab", "", "ylab", "",
                     "width", 720, "height", 440, "grid", true, "theme", "light",
                     "xlim", null, "ylim", null, "xticklabels", null,
                     "n_xticks", 6, "n_yticks", 6);
    }

    fn layer(self, m: map) -> any {
        self.layers.push(m);
        return self;
    }

    fn pick_x(self, x) -> list {
        if x == null {
            return self.x_data;
        }
        return as_floats(x);
    }

    fn pick_y(self, y) -> list {
        if y == null {
            return self.y_data;
        }
        return as_floats(y);
    }

    public fn point(self, x = null, y = null, o = null) -> any {
        return self.layer(map("kind", "point", "x", self.pick_x(x), "y", self.pick_y(y),
                              "o", o));
    }

    public fn line(self, x = null, y = null, o = null) -> any {
        return self.layer(map("kind", "line", "x", self.pick_x(x), "y", self.pick_y(y),
                              "o", o));
    }

    public fn bar(self, x = null, y = null, o = null) -> any {
        return self.layer(map("kind", "bar", "x", self.pick_x(x), "y", self.pick_y(y),
                              "o", o));
    }

    public fn hist(self, x = null, o = null) -> any {
        return self.layer(map("kind", "hist", "x", self.pick_x(x), "o", o));
    }

    public fn box(self, x = null, o = null) -> any {
        return self.layer(map("kind", "box", "x", self.pick_x(x), "o", o));
    }

    public fn violin(self, x = null, o = null) -> any {
        return self.layer(map("kind", "violin", "x", self.pick_x(x), "o", o));
    }

    public fn ecdf(self, x = null, o = null) -> any {
        return self.layer(map("kind", "ecdf", "x", self.pick_x(x), "o", o));
    }

    public fn smooth(self, x = null, y = null, o = null) -> any {
        return self.layer(map("kind", "smooth", "x", self.pick_x(x), "y", self.pick_y(y),
                              "o", o));
    }

    public fn hline(self, y: float, o = null) -> any {
        return self.layer(map("kind", "hline", "y", y, "o", o));
    }

    public fn vline(self, x: float, o = null) -> any {
        return self.layer(map("kind", "vline", "x", x, "o", o));
    }

    // --- options -----------------------------------------------------------

    public fn title(self, s: string) -> any {
        self.o["title"] = s;
        return self;
    }

    public fn subtitle(self, s: string) -> any {
        self.o["subtitle"] = s;
        return self;
    }

    public fn xlab(self, s: string) -> any {
        self.o["xlab"] = s;
        return self;
    }

    public fn ylab(self, s: string) -> any {
        self.o["ylab"] = s;
        return self;
    }

    public fn size(self, w: int, h: int) -> any {
        self.o["width"] = w;
        self.o["height"] = h;
        return self;
    }

    public fn xlim(self, lo: float, hi: float) -> any {
        self.o["xlim"] = list(lo, hi);
        return self;
    }

    public fn ylim(self, lo: float, hi: float) -> any {
        self.o["ylim"] = list(lo, hi);
        return self;
    }

    public fn xticks(self, labels: list) -> any {
        self.o["xticklabels"] = labels;
        return self;
    }

    public fn nogrid(self) -> any {
        self.o["grid"] = false;
        return self;
    }

    // --- domains -----------------------------------------------------------

    // public: the module-level figure helpers (plot_scatter & co.) read the
    // data domain to pad the frame; the 1.5.5 checker enforces privacy that
    // 1.5.4 only promised.
    public fn domains(self) -> map {
        let xlo = 1.0e308;
        let xhi = -1.0e308;
        let ylo = 1.0e308;
        let yhi = -1.0e308;
        let i = 0;
        while i < len(self.layers) {
            let l = self.layers[i];
            let kind = string(l["kind"]);
            if kind == "point" or kind == "line" or kind == "smooth" {
                let xs = l["x"];
                let ys = l["y"];
                let k = 0;
                while k < len(xs) {
                    let v = float(xs[k]);
                    if v < xlo {
                        xlo = v;
                    }
                    if v > xhi {
                        xhi = v;
                    }
                    k += 1;
                }
                k = 0;
                while k < len(ys) {
                    let v = float(ys[k]);
                    if v < ylo {
                        ylo = v;
                    }
                    if v > yhi {
                        yhi = v;
                    }
                    k += 1;
                }
            } else if kind == "hist" or kind == "ecdf" or kind == "box" or kind == "violin" {
                let xs = l["x"];
                let k = 0;
                while k < len(xs) {
                    let v = float(xs[k]);
                    if v < xlo {
                        xlo = v;
                    }
                    if v > xhi {
                        xhi = v;
                    }
                    k += 1;
                }
                if kind == "ecdf" {
                    ylo = 0.0;
                    yhi = 1.0;
                } else if kind == "hist" {
                    let o = l["o"];
                    let bins = int(opt(o, "bins", 20));
                    let hc = hist_counts(xs, bins, xlo, xhi);
                    let c = hc["counts"];
                    ylo = 0.0;
                    yhi = hi_of(c);
                } else {
                    let st = box_stats(xs);
                    ylo = min2(ylo, float(st["lo"]));
                    yhi = max2(yhi, float(st["hi"]));
                }
            } else if kind == "bar" {
                let xs = l["x"];
                let ys = l["y"];
                let k = 0;
                while k < len(xs) {
                    let v = float(xs[k]);
                    if v < xlo {
                        xlo = v;
                    }
                    if v > xhi {
                        xhi = v;
                    }
                    k += 1;
                }
                xlo = xlo - 0.5;
                xhi = xhi + 0.5;
                ylo = 0.0;
                k = 0;
                while k < len(ys) {
                    let v = float(ys[k]);
                    if v > yhi {
                        yhi = v;
                    }
                    if v < ylo {
                        ylo = v;
                    }
                    k += 1;
                }
            } else if kind == "hline" {
                ylo = min2(ylo, float(l["y"]));
                yhi = max2(yhi, float(l["y"]));
            } else if kind == "vline" {
                xlo = min2(xlo, float(l["x"]));
                xhi = max2(xhi, float(l["x"]));
            }
            i += 1;
        }
        if xlo > xhi {
            xlo = 0.0;
            xhi = 1.0;
        }
        if ylo > yhi {
            ylo = 0.0;
            yhi = 1.0;
        }
        let labels = self.o["xticklabels"];
        if labels != null {
            xlo = -0.6;
            xhi = float(len(labels)) - 0.4;
        }
        return map("xlo", xlo, "xhi", xhi, "ylo", ylo, "yhi", yhi);
    }

    fn legend_items(self) -> list {
        let items = list();
        let i = 0;
        while i < len(self.layers) {
            let l = self.layers[i];
            let o = l["o"];
            let lab = string(opt(o, "label", ""));
            if lab != "" {
                items.push(map("label", lab, "color", string(opt(o, "color", "#4c78a8"))));
            }
            i += 1;
        }
        return items;
    }

    public fn svg(self) -> string {
        let d = self.domains();
        let xlo = float(d["xlo"]);
        let xhi = float(d["xhi"]);
        let ylo = float(d["ylo"]);
        let yhi = float(d["yhi"]);
        let xpad = (xhi - xlo) * 0.04;
        let ypad = (yhi - ylo) * 0.07;
        if self.o["xticklabels"] != null {
            xpad = 0.0;
        }
        if ylo == 0.0 {
            yhi = yhi + ypad;
        } else {
            ylo = ylo - ypad;
            yhi = yhi + ypad;
        }
        xlo = xlo - xpad;
        xhi = xhi + xpad;
        if self.o["xlim"] != null {
            let lim = self.o["xlim"];
            xlo = float(lim[0]);
            xhi = float(lim[1]);
        }
        if self.o["ylim"] != null {
            let lim = self.o["ylim"];
            ylo = float(lim[0]);
            yhi = float(lim[1]);
        }
        let fr = Frame(int(self.o["width"]), int(self.o["height"]),
                       list(xlo, xhi), list(ylo, yhi), self.o);
        let i = 0;
        while i < len(self.layers) {
            let l = self.layers[i];
            let kind = string(l["kind"]);
            let o = l["o"];
            if kind == "point" {
                draw_points(fr, l["x"], l["y"], o);
            } else if kind == "line" {
                draw_path(fr, l["x"], l["y"], o);
            } else if kind == "bar" {
                draw_bars(fr, l["x"], l["y"], o);
            } else if kind == "hist" {
                draw_hist(fr, l["x"], o);
            } else if kind == "box" {
                draw_box_one(fr, l["x"], (xlo + xhi) * 0.5, o);
            } else if kind == "violin" {
                draw_violin_one(fr, l["x"], (xlo + xhi) * 0.5, o);
            } else if kind == "ecdf" {
                draw_ecdf(fr, l["x"], o);
            } else if kind == "smooth" {
                draw_smooth(fr, l["x"], l["y"], o);
            } else if kind == "hline" {
                let py = fr.y.map(float(l["y"]));
                fr.c.line(fr.px, py, fr.px + fr.pw, py,
                          string(opt(o, "color", "#8a97a3")),
                          float(opt(o, "width", 1.2)), string(opt(o, "dash", "5,4")));
            } else if kind == "vline" {
                let px = fr.x.map(float(l["x"]));
                fr.c.line(px, fr.py, px, fr.py + fr.ph,
                          string(opt(o, "color", "#8a97a3")),
                          float(opt(o, "width", 1.2)), string(opt(o, "dash", "5,4")));
            }
            i += 1;
        }
        return fr.finish(self.legend_items());
    }

    public fn save(self, path: string) -> string {
        return save_svg(self.svg(), path);
    }
}

// ---------------------------------------------------------------------------
// 6. Ready-made figures
// ---------------------------------------------------------------------------

/// Extra sentence for a write error: Spid3r has no `mkdir`, so a path with a
/// directory component fails when that directory does not exist.
fn dir_hint(path: string) -> string {
    let i = 0;
    while i < len(path) {
        if path[i] == "/" {
            return " (Spid3r cannot create directories — create the parent folder first)";
        }
        i += 1;
    }
    return "";
}

/// Write an SVG string to disk; returns the path, or throws with the reason.
public fn save_svg(svg: string, path: string) -> string {
    let res = write_file(path, svg);
    if res.is_err() {
        throw "save_svg: cannot write " + path + ": " + string(res.unwrap_err()) +
              dir_hint(path);
    }
    return path;
}

/// Scatter plot, optionally coloured by group labels and with an OLS line.
public fn plot_scatter(x, y, o = null) -> string {
    let g = GG(x, y);
    let pts = map();
    if o != null {
        pts = o;
    }
    g.point(null, null, pts);
    if truthy(opt(o, "smooth", false)) {
        g.smooth(null, null, map("color", string(opt(o, "smooth_color", "#e45756"))));
    }
    g.title(string(opt(o, "title", "")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab(string(opt(o, "xlab", "")));
    g.ylab(string(opt(o, "ylab", "")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    let items = list();
    let groups = as_items(opt(o, "groups", null));
    if len(groups) > 0 {
        let names = opt(o, "group_names", null);
        let seen = list();
        let i = 0;
        while i < len(groups) {
            let gi = int(float(groups[i]));
            if not contains_int(seen, gi) {
                seen.push(gi);
                let lab = "group " + string(gi);
                if names != null and gi < len(names) {
                    lab = string(names[gi]);
                }
                items.push(map("label", lab, "color", palette_color(gi)));
            }
            i += 1;
        }
    }
    let d = g.domains();
    let xpad = (float(d["xhi"]) - float(d["xlo"])) * 0.04;
    let ypad = (float(d["yhi"]) - float(d["ylo"])) * 0.07;
    let fr = Frame(int(opt(o, "width", 720)), int(opt(o, "height", 440)),
                   list(float(d["xlo"]) - xpad, float(d["xhi"]) + xpad),
                   list(float(d["ylo"]) - ypad, float(d["yhi"]) + ypad), g.o);
    draw_points(fr, g.x_data, g.y_data, pts);
    if truthy(opt(o, "smooth", false)) {
        draw_smooth(fr, g.x_data, g.y_data, map("color", string(opt(o, "smooth_color", "#e45756"))));
    }
    return fr.finish(items);
}

fn contains_int(xs: list, v: int) -> bool {
    let i = 0;
    while i < len(xs) {
        if int(xs[i]) == v {
            return true;
        }
        i += 1;
    }
    return false;
}

/// Line chart. `y` may be a list of series (each a list), with `series_names`.
public fn plot_line(x, y, o = null) -> string {
    let series = list();
    if type_of(y) == "list" and len(y) > 0 and type_of(y[0]) == "list" {
        series = y;
    } else if type_of(y) == "list" and len(y) > 0 and ll.is_array(y[0]) {
        series = y;
    } else {
        series = list(y);
    }
    let names = opt(o, "series_names", null);
    let g = GG(x, null);
    let i = 0;
    while i < len(series) {
        let lab = "";
        if names != null and i < len(names) {
            lab = string(names[i]);
        }
        g.line(null, series[i], map("color", palette_color(i), "label", lab,
                                    "width", float(opt(o, "width_px", 1.9))));
        i += 1;
    }
    g.title(string(opt(o, "title", "")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab(string(opt(o, "xlab", "")));
    g.ylab(string(opt(o, "ylab", "")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Histogram with optional kernel density overlay.
public fn plot_hist(x, o = null) -> string {
    let g = GG(x, null);
    g.hist(null, map("bins", int(opt(o, "bins", 20)),
                     "color", string(opt(o, "color", "#4c78a8")),
                     "density", truthy(opt(o, "density", false))));
    g.title(string(opt(o, "title", "")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab(string(opt(o, "xlab", "")));
    g.ylab(string(opt(o, "ylab", "count")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Bar chart from labels and values (vertical).
public fn plot_bar(labels, values, o = null) -> string {
    let vs = as_floats(values);
    let xs = list();
    let i = 0;
    while i < len(vs) {
        xs.push(float(i));
        i += 1;
    }
    let g = GG(xs, vs);
    g.bar(null, null, map("color", string(opt(o, "color", "#4c78a8")),
                          "width_frac", float(opt(o, "bar_width", 0.7))));
    g.xticks(as_items(labels));
    g.title(string(opt(o, "title", "")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab(string(opt(o, "xlab", "")));
    g.ylab(string(opt(o, "ylab", "")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Box plots. `data` is a list of samples (one box per sample) or a flat list.
public fn plot_box(data, o = null) -> string {
    let samples = list();
    if type_of(data) == "list" and len(data) > 0 and type_of(data[0]) == "list" {
        samples = data;
    } else {
        samples = list(as_floats(data));
    }
    let names = opt(o, "names", null);
    let all = list();
    let i = 0;
    while i < len(samples) {
        let s = as_floats(samples[i]);
        let j = 0;
        while j < len(s) {
            all.push(s[j]);
            j += 1;
        }
        i += 1;
    }
    let labels = list();
    i = 0;
    while i < len(samples) {
        let lab = "s" + string(i + 1);
        if names != null and i < len(names) {
            lab = string(names[i]);
        }
        labels.push(lab);
        i += 1;
    }
    let dlo = lo_of(all);
    let dhi = hi_of(all);
    let pad = (dhi - dlo) * 0.12;
    let fr = Frame(int(opt(o, "width", 720)), int(opt(o, "height", 440)),
                   list(-0.6, float(len(samples)) - 0.4),
                   list(dlo - pad, dhi + pad), map(
                       "title", string(opt(o, "title", "")),
                       "subtitle", string(opt(o, "subtitle", "")),
                       "xlab", string(opt(o, "xlab", "")),
                       "ylab", string(opt(o, "ylab", "")),
                       "xticklabels", labels,
                       "n_xticks", 6,
                       "n_yticks", 6));
    i = 0;
    while i < len(samples) {
        draw_box_one(fr, as_floats(samples[i]), float(i),
                     map("color", palette_color(i)));
        i += 1;
    }
    return fr.finish(list());
}

/// Violin plots (kernel density) with an inner box summary.
public fn plot_violin(data, o = null) -> string {
    let samples = list();
    if type_of(data) == "list" and len(data) > 0 and type_of(data[0]) == "list" {
        samples = data;
    } else {
        samples = list(as_floats(data));
    }
    let names = opt(o, "names", null);
    let all = list();
    let i = 0;
    while i < len(samples) {
        let s = as_floats(samples[i]);
        let j = 0;
        while j < len(s) {
            all.push(s[j]);
            j += 1;
        }
        i += 1;
    }
    let dlo = lo_of(all);
    let dhi = hi_of(all);
    let pad = (dhi - dlo) * 0.12;
    let labels = list();
    i = 0;
    while i < len(samples) {
        let lab = "s" + string(i + 1);
        if names != null and i < len(names) {
            lab = string(names[i]);
        }
        labels.push(lab);
        i += 1;
    }
    let fr = Frame(int(opt(o, "width", 720)), int(opt(o, "height", 440)),
                   list(-0.6, float(len(samples)) - 0.4),
                   list(dlo - pad, dhi + pad), map(
                       "title", string(opt(o, "title", "")),
                       "subtitle", string(opt(o, "subtitle", "")),
                       "xlab", string(opt(o, "xlab", "")),
                       "ylab", string(opt(o, "ylab", "")),
                       "xticklabels", labels,
                       "n_xticks", 6,
                       "n_yticks", 6));
    i = 0;
    while i < len(samples) {
        draw_violin_one(fr, as_floats(samples[i]), float(i),
                        map("color", palette_color(i)));
        i += 1;
    }
    return fr.finish(list());
}

/// Empirical CDF.
public fn plot_ecdf(x, o = null) -> string {
    let g = GG(x, null);
    g.ecdf(null, map("color", string(opt(o, "color", "#4c78a8"))));
    g.title(string(opt(o, "title", "")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab(string(opt(o, "xlab", "")));
    g.ylab(string(opt(o, "ylab", "F(x)")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Normal Q-Q plot: sample quantiles against theoretical normal quantiles.
public fn plot_qq(x, o = null) -> string {
    let s = u.sort_floats(as_floats(x));
    let n = len(s);
    let th = list();
    let ob = list();
    let i = 0;
    while i < n {
        let p = (float(i) + 0.5) / float(n);
        th.push(ll.norm_ppf(p));
        ob.push(float(s[i]));
        i += 1;
    }
    let mean = 0.0;
    let sd = 0.0;
    i = 0;
    while i < n {
        mean += float(s[i]);
        i += 1;
    }
    mean = u.safe_div(mean, float(n));
    i = 0;
    while i < n {
        let d = float(s[i]) - mean;
        sd += d * d;
        i += 1;
    }
    sd = sqrt(u.safe_div(sd, float(max2(1.0, float(n) - 1.0))));
    let g = GG(th, ob);
    g.point(null, null, map("color", "#4c78a8", "size", 2.6, "alpha", 0.85));
    let t0 = ll.norm_ppf(0.5 / float(n));
    let t1 = ll.norm_ppf(1.0 - 0.5 / float(n));
    g.line(list(t0, t1), list(mean + sd * t0, mean + sd * t1),
           map("color", "#e45756", "width", 1.6, "dash", "6,4"));
    g.title(string(opt(o, "title", "Normal Q-Q")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab(string(opt(o, "xlab", "theoretical quantile")));
    g.ylab(string(opt(o, "ylab", "sample quantile")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Generic heatmap of a matrix (list of rows or NDArray).
public fn plot_heatmap(m, o = null) -> string {
    let rows = matrix_rows(m);
    let nr = len(rows);
    let nc = 0;
    if nr > 0 {
        nc = len(rows[0]);
    }
    let lo = 1.0e308;
    let hi = -1.0e308;
    let i = 0;
    while i < nr {
        let j = 0;
        while j < nc {
            let v = float(rows[i][j]);
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
            j += 1;
        }
        i += 1;
    }
    if lo > hi {
        lo = 0.0;
        hi = 1.0;
    }
    // explicit limits matter for correlations: the diverging midpoint must be 0,
    // not the mean of the observed values, or every positive r looks "negative".
    if o != null and o.has("vmin") {
        lo = float(o["vmin"]);
    }
    if o != null and o.has("vmax") {
        hi = float(o["vmax"]);
    }
    let rlabels = opt(o, "row_labels", null);
    let clabels = opt(o, "col_labels", null);
    let title = string(opt(o, "title", ""));
    let w = int(opt(o, "width", 720));
    let left = 70.0;
    if rlabels != null {
        let k = 0;
        let wmax = 0.0;
        while k < len(rlabels) {
            let ww = float(len(string(rlabels[k]))) * 5.6;
            if ww > wmax {
                wmax = ww;
            }
            k += 1;
        }
        left = left + wmax * 0.4;
    }
    let top = 54.0;
    let bottom = 30.0;
    if clabels != null {
        bottom = 76.0;
    }
    let h = int(opt(o, "height", 440));
    let pw = float(w) - left - 30.0;
    let ph = float(h) - top - bottom;
    let cw = pw / float(max2(1.0, float(nc)));
    let ch = ph / float(max2(1.0, float(nr)));
    let c = Canvas(w, h);
    c.rect(0.0, 0.0, float(w), float(h), "#ffffff");
    let diverging = truthy(opt(o, "diverging", false));
    let show_vals = truthy(opt(o, "values", false));
    let mid = (lo + hi) * 0.5;
    if o != null and o.has("mid") {
        mid = float(o["mid"]);
    }
    i = 0;
    while i < nr {
        let j = 0;
        while j < nc {
            let v = float(rows[i][j]);
            let t = 0.0;
            if diverging {
                let span = max2(abs(mid - lo), abs(hi - mid));
                t = 0.5 + 0.5 * u.safe_div(v - mid, span);
            } else {
                t = u.safe_div(v - lo, hi - lo);
            }
            let fill = seq_color(t);
            if diverging {
                fill = div_color(t);
            }
            let x = left + cw * float(j);
            let y = top + ch * float(i);
            c.rect(x + 0.5, y + 0.5, cw - 1.0, ch - 1.0, fill, "none", 0.0, 1.0);
            if show_vals and cw > 26.0 and ch > 16.0 {
                let txt = u.fmt_float(v, 2);
                if abs(v - floor(v)) < 1.0e-9 {
                    txt = u.fmt_float(v, 0);
                }
                c.text(x + cw * 0.5, y + ch * 0.5 + 3.2, txt, 8.6, "middle", ink_on(fill));
            }
            j += 1;
        }
        i += 1;
    }
    if rlabels != null {
        i = 0;
        while i < nr and i < len(rlabels) {
            c.text(left - 8.0, top + ch * float(i) + ch * 0.5 + 3.2,
                   string(rlabels[i]), 9.2, "end", "#3b4855");
            i += 1;
        }
    }
    if clabels != null {
        let long = 0;
        i = 0;
        while i < len(clabels) {
            if len(string(clabels[i])) > long {
                long = len(string(clabels[i]));
            }
            i += 1;
        }
        let rotate = -40.0;
        if nc <= 4 and long <= 5 {
            rotate = 0.0;
        }
        i = 0;
        while i < nc and i < len(clabels) {
            let x = left + cw * float(i) + cw * 0.5;
            if rotate == 0.0 {
                c.text(x, top + ph + 14.0, string(clabels[i]), 9.2, "middle", "#3b4855");
            } else {
                c.text(x, top + ph + 10.0, string(clabels[i]), 9.2, "end", "#3b4855", "normal", rotate);
            }
            i += 1;
        }
    }
    if title != "" {
        c.text(18.0, 26.0, title, 14.0, "start", "#16212b", "600");
    }
    let sub = string(opt(o, "subtitle", ""));
    if sub != "" {
        c.text(18.0, 41.0, sub, 10.5, "start", "#6b7a88");
    }
    // colour bar legend
    let bx = float(w) - 26.0;
    let by = top;
    let bh = ph;
    let steps = 24;
    let k = 0;
    while k < steps {
        let t = 1.0 - float(k) / float(steps - 1);
        let fill = seq_color(t);
        if diverging {
            fill = div_color(t);
        }
        c.rect(bx, by + bh * float(k) / float(steps), 10.0, bh / float(steps) + 0.6, fill);
        k += 1;
    }
    c.text(bx - 2.0, by - 4.0, u.fmt_float(hi, 2), 8.4, "end", "#6b7a88");
    c.text(bx - 2.0, by + bh + 10.0, u.fmt_float(lo, 2), 8.4, "end", "#6b7a88");
    return c.render();
}

/// Rows of a matrix as lists (accepts NDArray or list-of-lists).
public fn matrix_rows(m) -> list {
    let out = list();
    if m == null {
        return out;
    }
    if ll.is_array(m) {
        let sh = m.shape;
        let nr = int(sh[0]);
        let nc = 1;
        if len(sh) > 1 {
            nc = int(sh[1]);
        }
        let d = m.data;
        let i = 0;
        while i < nr {
            let row = list();
            let j = 0;
            while j < nc {
                row.push(float(d[i * nc + j]));
                j += 1;
            }
            out.push(row);
            i += 1;
        }
        return out;
    }
    if type_of(m) == "list" {
        if len(m) > 0 and type_of(m[0]) == "list" {
            let i = 0;
            while i < len(m) {
                out.push(as_floats(m[i]));
                i += 1;
            }
            return out;
        }
        let i = 0;
        while i < len(m) {
            out.push(list(float(m[i])));
            i += 1;
        }
        return out;
    }
    return out;
}

/// Correlation matrix heatmap with coefficients printed in each cell.
public fn plot_corr(X, names = null, o = null) -> string {
    let rows = matrix_rows(X);
    let nr = len(rows);
    let nc = 0;
    if nr > 0 {
        nc = len(rows[0]);
    }
    let corr = list();
    let i = 0;
    while i < nc {
        let row = list();
        let j = 0;
        while j < nc {
            row.push(pearson_cols(rows, i, j));
            j += 1;
        }
        corr.push(row);
        i += 1;
    }
    let labels = names;
    if labels == null {
        let l = list();
        i = 0;
        while i < nc {
            l.push("x" + string(i + 1));
            i += 1;
        }
        labels = l;
    }
    return plot_heatmap(corr, map("row_labels", labels, "col_labels", labels,
                                  "diverging", true, "values", true,
                                  "vmin", -1.0, "vmax", 1.0, "mid", 0.0,
                                  "title", string(opt(o, "title", "Correlation")),
                                  "subtitle", string(opt(o, "subtitle", "Pearson r")),
                                  "width", int(opt(o, "width", 720)),
                                  "height", int(opt(o, "height", 440))));
}

fn pearson_cols(rows: list, a: int, b: int) -> float {
    let n = len(rows);
    if n < 2 {
        return 0.0;
    }
    let ma = 0.0;
    let mb = 0.0;
    let i = 0;
    while i < n {
        ma += float(rows[i][a]);
        mb += float(rows[i][b]);
        i += 1;
    }
    ma = ma / float(n);
    mb = mb / float(n);
    let sab = 0.0;
    let saa = 0.0;
    let sbb = 0.0;
    i = 0;
    while i < n {
        let da = float(rows[i][a]) - ma;
        let db = float(rows[i][b]) - mb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
        i += 1;
    }
    return u.safe_div(sab, sqrt(saa * sbb));
}

/// Confusion matrix heatmap. Accepts (y_true, y_pred) or a matrix.
public fn plot_confusion(y_true, y_pred, labels = null, o = null) -> string {
    let cm = met.confusion_matrix(y_true, y_pred, labels);
    let rows = matrix_rows(cm);
    let k = len(rows);
    let labs = labels;
    if labs == null {
        labs = list();
        let i = 0;
        while i < k {
            labs.push(u.fmt_float(float(i), 0));
            i += 1;
        }
    }
    let total = 0.0;
    let correct = 0.0;
    let i = 0;
    while i < k {
        let j = 0;
        while j < k {
            let v = float(rows[i][j]);
            total += v;
            if i == j {
                correct += v;
            }
            j += 1;
        }
        i += 1;
    }
    let acc = u.safe_div(correct, total);
    let sub = string(opt(o, "subtitle", "accuracy " + u.fmt_float(acc, 4)));
    return plot_heatmap(cm, map("row_labels", labs, "col_labels", labs,
                                "values", true, "diverging", false,
                                "title", string(opt(o, "title", "Confusion matrix")),
                                "subtitle", sub,
                                "width", int(opt(o, "width", 560)),
                                "height", int(opt(o, "height", 520))));
}

/// ROC curve with the AUC in the subtitle.
public fn plot_roc(y_true, scores, o = null) -> string {
    let r = met.roc_curve(y_true, scores);
    let fpr = as_floats(r["fpr"]);
    let tpr = as_floats(r["tpr"]);
    let auc = met.roc_auc_binary(y_true, scores);
    let g = GG(fpr, tpr);
    g.line(null, null, map("color", "#4c78a8", "width", 2.4));
    g.line(list(0.0, 1.0), list(0.0, 1.0), map("color", "#b0bac4", "width", 1.2, "dash", "5,4"));
    g.xlim(-0.03, 1.03);
    g.ylim(-0.03, 1.03);
    g.title(string(opt(o, "title", "ROC curve")));
    g.subtitle("AUC = " + u.fmt_float(auc, 4));
    g.xlab("false positive rate");
    g.ylab("true positive rate");
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Precision-recall curve.
public fn plot_pr(y_true, scores, o = null) -> string {
    let r = met.precision_recall_curve(y_true, scores);
    let prec = as_floats(r["precision"]);
    let rec = as_floats(r["recall"]);
    let g = GG(rec, prec);
    g.line(null, null, map("color", "#54a24b", "width", 2.0));
    g.xlim(-0.03, 1.03);
    g.ylim(-0.03, 1.06);
    g.title(string(opt(o, "title", "Precision-recall")));
    let ap = met.average_precision_score(y_true, scores);
    g.subtitle("average precision = " + u.fmt_float(ap, 4));
    g.xlab("recall");
    g.ylab("precision");
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Residuals against fitted values, with a zero line.
public fn plot_residuals(y_true, y_pred, o = null) -> string {
    let yt = as_floats(y_true);
    let yp = as_floats(y_pred);
    let res = list();
    let i = 0;
    while i < len(yt) and i < len(yp) {
        res.push(yt[i] - yp[i]);
        i += 1;
    }
    let g = GG(yp, res);
    g.point(null, null, map("color", "#4c78a8", "size", 3.0, "alpha", 0.8));
    g.hline(0.0, map("color", "#e45756", "dash", "6,4"));
    g.title(string(opt(o, "title", "Residuals vs fitted")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab(string(opt(o, "xlab", "fitted")));
    g.ylab(string(opt(o, "ylab", "residual")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Learning curve: training and validation score against training-set size.
public fn plot_learning_curve(sizes, train_scores, test_scores, o = null) -> string {
    let g = GG(as_floats(sizes), null);
    g.line(null, as_floats(train_scores),
           map("color", "#4c78a8", "label", "train", "width", 2.0));
    g.point(null, as_floats(train_scores), map("color", "#4c78a8", "size", 3.0));
    g.line(null, as_floats(test_scores),
           map("color", "#e45756", "label", "validation", "width", 2.0));
    g.point(null, as_floats(test_scores), map("color", "#e45756", "size", 3.0));
    g.title(string(opt(o, "title", "Learning curve")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab(string(opt(o, "xlab", "training examples")));
    g.ylab(string(opt(o, "ylab", "score")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Validation curve: score against one hyper-parameter.
public fn plot_validation_curve(params, train_scores, test_scores, o = null) -> string {
    let g = GG(as_floats(params), null);
    g.line(null, as_floats(train_scores),
           map("color", "#4c78a8", "label", "train", "width", 2.0));
    g.point(null, as_floats(train_scores), map("color", "#4c78a8", "size", 3.0));
    g.line(null, as_floats(test_scores),
           map("color", "#e45756", "label", "validation", "width", 2.0));
    g.point(null, as_floats(test_scores), map("color", "#e45756", "size", 3.0));
    g.title(string(opt(o, "title", "Validation curve")));
    g.xlab(string(opt(o, "xlab", "parameter")));
    g.ylab(string(opt(o, "ylab", "score")));
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Horizontal feature-importance bars, sorted by |value|.
///
/// Accepts either `(names, values)` or the list of maps returned by
/// `explain.feature_importance` (`map("feature", …, "importance", …)`).
public fn plot_importance(names, values = null, o = null) -> string {
    if values == null and type_of(names) == "list" and len(names) > 0 and
       type_of(names[0]) == "map" {
        let ns = list();
        let vs2 = list();
        let k = 0;
        while k < len(names) {
            ns.push(string(names[k]["feature"]));
            vs2.push(float(names[k]["importance"]));
            k += 1;
        }
        names = ns;
        values = vs2;
    }
    let vs = as_floats(values);
    let order = u.argsort_floats(abs_list(vs), true);
    return hbar_chart(names, vs, order, map(
        "title", string(opt(o, "title", "Feature importance")),
        "subtitle", string(opt(o, "subtitle", "")),
        "xlab", string(opt(o, "xlab", "importance")),
        "color", string(opt(o, "color", "#4c78a8")),
        "values", truthy(opt(o, "show_values", true)),
        "width", int(opt(o, "width", 720)),
        "height", int(opt(o, "height", 420))));
}

fn abs_list(xs: list) -> list {
    let out = list();
    let i = 0;
    while i < len(xs) {
        let v = float(xs[i]);
        if v < 0.0 {
            v = -v;
        }
        out.push(v);
        i += 1;
    }
    return out;
}

/// Horizontal bars, one row per label, drawn in the given order.
fn hbar_chart(names, values, order: list, o: map) -> string {
    let n = len(order);
    let w = int(opt(o, "width", 720));
    let h = int(opt(o, "height", 420));
    let title = string(opt(o, "title", ""));
    let sub = string(opt(o, "subtitle", ""));
    let left = 90.0;
    let k = 0;
    let wmax = 0.0;
    while k < len(order) {
        let idx = int(order[k]);
        if names != null and idx < len(names) {
            let ww = float(len(string(names[idx]))) * 5.8;
            if ww > wmax {
                wmax = ww;
            }
        }
        k += 1;
    }
    if wmax > left - 20.0 {
        left = wmax + 22.0;
    }
    let top = 52.0;
    let bottom = 46.0;
    let right = 46.0;
    let pw = float(w) - left - right;
    let ph = float(h) - top - bottom;
    let vmax = hi_of(abs_list(values));
    let span = vmax * 1.08;
    if vmax <= 0.0 {
        span = 1.0;
    }
    let c = Canvas(w, h);
    c.rect(0.0, 0.0, float(w), float(h), "#ffffff");
    let row = ph / float(max2(1.0, float(n)));
    let col = string(opt(o, "color", "#4c78a8"));
    let show_vals = truthy(opt(o, "values", true));
    let i = 0;
    while i < n {
        let idx = int(order[i]);
        let v = float(values[idx]);
        let y = top + row * float(i);
        let bar_w = abs(v) / span * pw;
        let x0 = left;
        if v < 0.0 {
            x0 = left + pw - bar_w;
        }
        c.rect(x0, y + row * 0.16, bar_w, row * 0.68, col, "none", 0.0, 0.9);
        let lab = "";
        if names != null and idx < len(names) {
            lab = string(names[idx]);
        }
        c.text(left - 8.0, y + row * 0.5 + 3.4, lab, 9.6, "end", "#3b4855");
        if show_vals {
            let tx = x0 + bar_w + 5.0;
            if v < 0.0 {
                tx = x0 - 5.0;
            }
            c.text(tx, y + row * 0.5 + 3.4, u.fmt_float(v, 3), 9.0, "start", "#6b7a88");
        }
        i += 1;
    }
    c.line(left, top, left, top + ph, "#2b3945", 1.0);
    c.line(left, top + ph, left + pw, top + ph, "#2b3945", 1.0);

    // x scale: without tick labels the bars have no readable magnitude
    let xs = LinearScale(0.0, span, left, left + pw);
    let xt = xs.ticks(5);
    let step = 1.0;
    if len(xt) > 1 {
        step = abs(float(xt[1]) - float(xt[0]));
    }
    let t = 0;
    while t < len(xt) {
        let px = xs.map(float(xt[t]));
        if px >= left - 0.5 and px <= left + pw + 0.5 {
            c.line(px, top + ph, px, top + ph + 4.0, "#2b3945", 1.0);
            let txt = fmt_axis(float(xt[t]), step);
            let half = text_w(txt, 9.5) * 0.5;
            let anch = "middle";
            if px - half < left - 1.0 {
                anch = "start";
            } else if px + half > left + pw + 1.0 {
                anch = "end";
            }
            c.text(px, top + ph + 16.0, txt, 9.5, anch, "#6b7a88");
        }
        t += 1;
    }
    if title != "" {
        c.text(18.0, 26.0, title, 14.0, "start", "#16212b", "600");
    }
    if sub != "" {
        c.text(18.0, 41.0, sub, 10.5, "start", "#6b7a88");
    }
    let xlab = string(opt(o, "xlab", ""));
    if xlab != "" {
        c.text(left + pw * 0.5, float(h) - 12.0, xlab, 10.5, "middle", "#2b3945");
    }
    return c.render();
}

/// SHAP-style waterfall: per-feature contributions from the base value to the
/// model's prediction for one sample.
public fn plot_waterfall(names, contributions, base: float, pred: float, o = null) -> string {
    let cs = as_floats(contributions);
    let order = u.argsort_floats(abs_list(cs), true);
    let n = len(order);
    let w = int(opt(o, "width", 720));
    let h = int(opt(o, "height", 420));
    let left = 110.0;
    let top = 70.0;
    let bottom = 40.0;
    let pw = float(w) - left - 40.0;
    let ph = float(h) - top - bottom;
    let lo = base;
    let hi = base;
    let i = 0;
    while i < n {
        let v = float(cs[i]);
        if v < 0.0 {
            lo = lo + v;
        } else {
            hi = hi + v;
        }
        i += 1;
    }
    if pred < lo {
        lo = pred;
    }
    if pred > hi {
        hi = pred;
    }
    let span = hi - lo;
    if span <= 0.0 {
        span = 1.0;
    }
    // headroom so the last bar's value label does not run off the canvas
    hi = hi + span * 0.08;
    span = hi - lo;
    let c = Canvas(w, h);
    c.rect(0.0, 0.0, float(w), float(h), "#ffffff");
    let row = ph / float(max2(1.0, float(n)));
    let run = base;
    i = 0;
    while i < n {
        let idx = int(order[i]);
        let v = float(cs[idx]);
        let y = top + row * float(i);
        let x_start = left + (run - lo) / span * pw;
        let x_end = left + (run + v - lo) / span * pw;
        let fill = "#e45756";
        if v < 0.0 {
            fill = "#4c78a8";
        }
        c.rect(x_start, y + row * 0.16, x_end - x_start, row * 0.68, fill, "none", 0.0, 0.9);
        let lab = "";
        if names != null and idx < len(names) {
            lab = string(names[idx]);
        }
        c.text(left - 8.0, y + row * 0.5 + 3.4, lab, 9.6, "end", "#3b4855");
        c.text(max2(x_start, x_end) + 5.0, y + row * 0.5 + 3.4,
               u.fmt_float(v, 3), 9.0, "start", "#6b7a88");
        run = run + v;
        i += 1;
    }
    let bx = left + (base - lo) / span * pw;
    c.line(bx, top - 8.0, bx, top + ph + 6.0, "#8a97a3", 1.2, "4,4");
    c.text(bx, top - 12.0, "E[f(x)] = " + u.fmt_float(base, 3), 9.4, "middle", "#6b7a88");
    let px = left + (pred - lo) / span * pw;
    c.line(px, top - 6.0, px, top + ph + 6.0, "#1c2733", 1.2);
    c.text(px, top + ph + 18.0, "f(x) = " + u.fmt_float(pred, 3), 9.4, "middle", "#1c2733");
    let title = string(opt(o, "title", "SHAP waterfall"));
    c.text(18.0, 26.0, title, 14.0, "start", "#16212b", "600");
    let sub = string(opt(o, "subtitle", "red pushes up, blue pushes down"));
    if sub != "" {
        c.text(18.0, 41.0, sub, 10.5, "start", "#6b7a88");
    }
    return c.render();
}

/// Scree plot: explained variance ratio per component, with a cumulative line.
public fn plot_scree(explained_ratio, o = null) -> string {
    let r = as_floats(explained_ratio);
    let xs = list();
    let cum = list();
    let run = 0.0;
    let i = 0;
    while i < len(r) {
        xs.push(float(i + 1));
        run += r[i];
        cum.push(run);
        i += 1;
    }
    let g = GG(xs, r);
    g.bar(null, null, map("color", "#4c78a8", "width_frac", 0.62, "label", "individual"));
    g.line(null, cum, map("color", "#e45756", "width", 2.0, "label", "cumulative"));
    g.point(null, cum, map("color", "#e45756", "size", 3.0));
    g.ylim(0.0, 1.05);
    g.title(string(opt(o, "title", "Explained variance")));
    g.subtitle(string(opt(o, "subtitle", "")));
    g.xlab("component");
    g.ylab("variance ratio");
    if o != null and o.has("width") {
        g.size(int(o["width"]), int(opt(o, "height", 440)));
    }
    return g.svg();
}

/// Silhouette plot: one horizontal bar per sample, grouped and sorted by cluster.
public fn plot_silhouette(X, labels, o = null) -> string {
    let s = met.silhouette_samples(X, labels);
    let ls = as_floats(labels);
    let order = u.argsort_floats(ls, false);
    let n = len(order);
    let w = int(opt(o, "width", 720));
    let h = int(opt(o, "height", 460));
    let left = 74.0;
    let top = 54.0;
    let bottom = 44.0;
    let pw = float(w) - left - 30.0;
    let ph = float(h) - top - bottom;
    let lo = min2(lo_of(s), -0.2);
    let hi = max2(hi_of(s), 1.0);
    let span = hi - lo;
    let c = Canvas(w, h);
    c.rect(0.0, 0.0, float(w), float(h), "#ffffff");
    let x0 = left + (0.0 - lo) / span * pw;
    let row = ph / float(max2(1.0, float(n)));
    let i = 0;
    while i < n {
        let idx = int(order[i]);
        let v = float(s[idx]);
        let y = top + row * float(i);
        let col = palette_color(int(ls[idx]));
        let x1 = left + (v - lo) / span * pw;
        c.rect(x0, y, x1 - x0, max2(0.6, row - 0.2), col, "none", 0.0, 0.9);
        i += 1;
    }
    c.line(x0, top, x0, top + ph, "#2b3945", 1.0);
    c.line(left, top + ph, left + pw, top + ph, "#2b3945", 1.0);
    c.text(x0, top + ph + 16.0, "0", 9.4, "middle", "#6b7a88");
    c.text(left + pw, top + ph + 16.0, u.fmt_float(hi, 2), 9.4, "middle", "#6b7a88");
    c.text(left - 8.0, top + 4.0, "samples sorted by cluster", 9.2, "end", "#6b7a88");
    let mean_s = u.safe_div(sum_list(s), float(max2(1, n)));
    c.line(left + (mean_s - lo) / span * pw, top, left + (mean_s - lo) / span * pw,
           top + ph, "#1c2733", 1.2, "5,4");
    c.text(18.0, 26.0, string(opt(o, "title", "Silhouette")), 14.0, "start", "#16212b", "600");
    c.text(18.0, 41.0, "mean = " + u.fmt_float(mean_s, 3), 10.5, "start", "#6b7a88");
    c.text(left + pw * 0.5, float(h) - 10.0, "silhouette coefficient", 10.5, "middle", "#2b3945");
    return c.render();
}

fn sum_list(xs: list) -> float {
    let s = 0.0;
    let i = 0;
    while i < len(xs) {
        s += float(xs[i]);
        i += 1;
    }
    return s;
}

/// Pair plot: scatter panels off the diagonal, histograms on it.
public fn plot_pairplot(X, names = null, o = null) -> string {
    let rows = matrix_rows(X);
    let n = len(rows);
    let d = 0;
    if n > 0 {
        d = len(rows[0]);
    }
    if d > 5 {
        d = 5;
    }
    let labs = names;
    if labs == null {
        labs = list();
        let i = 0;
        while i < d {
            labs.push("x" + string(i + 1));
            i += 1;
        }
    }
    let cell = int(opt(o, "cell", 150));
    let left = 46;
    let top = 34;
    let w = d * cell + left + 16;
    let h = d * cell + top + 30;
    let c = Canvas(w, h);
    c.rect(0.0, 0.0, float(w), float(h), "#ffffff");
    let groups = as_items(opt(o, "groups", null));
    let i = 0;
    while i < d {
        let j = 0;
        while j < d {
            let ox = float(left + j * cell);
            let oy = float(top + i * cell);
            let col_i = col_of(rows, i);
            let col_j = col_of(rows, j);
            let lo_i = lo_of(col_i);
            let hi_i = hi_of(col_i);
            let lo_j = lo_of(col_j);
            let hi_j = hi_of(col_j);
            let pi = (hi_i - lo_i) * 0.08;
            let pj = (hi_j - lo_j) * 0.08;
            let sub = map("margin_left", 30, "margin_right", 10,
                          "margin_top", 8, "margin_bottom", 20,
                          "grid", true, "background", false,
                          "n_xticks", 3, "n_yticks", 3);
            let fr = Frame(cell, cell, list(lo_j - pj, hi_j + pj),
                           list(lo_i - pi, hi_i + pi), sub);
            if i == j {
                let hc = hist_counts(col_i, 12, lo_i, hi_i);
                let counts = hc["counts"];
                let cw = float(hc["width"]);
                let peak = max2(1.0, hi_of(counts));
                let k = 0;
                while k < len(counts) {
                    let xa = fr.x.map(lo_i + cw * float(k));
                    let xb = fr.x.map(lo_i + cw * float(k + 1));
                    let yb = fr.y.map(float(counts[k]) / peak * 0.92);
                    fr.c.rect(xa, yb, xb - xa - 0.5, fr.y.map(0.0) - yb,
                              "#4c78a8", "none", 0.0, 0.75);
                    k += 1;
                }
            } else {
                let k = 0;
                while k < n {
                    let cx = fr.x.map(float(rows[k][j]));
                    let cy = fr.y.map(float(rows[k][i]));
                    let col = "#4c78a8";
                    if k < len(groups) {
                        col = palette_color(int(float(groups[k])));
                    }
                    fr.c.circle(cx, cy, 1.9, col, "none", 0.0, 0.6);
                    k += 1;
                }
            }
            c.raw("<g transform=\"translate(" + f2(ox) + "," + f2(oy) + ")\">" +
                  strip_svg(fr.c.render()) + "</g>");
            if i == d - 1 {
                c.text(ox + float(cell) * 0.5, oy + float(cell) + 13.0,
                       string(labs[j]), 9.4, "middle", "#3b4855");
            }
            if j == 0 {
                c.text(ox - 6.0, oy + float(cell) * 0.5,
                       string(labs[i]), 9.4, "end", "#3b4855");
            }
            j += 1;
        }
        i += 1;
    }
    c.text(14.0, 20.0, string(opt(o, "title", "Pair plot")), 13.5, "start", "#16212b", "600");
    return c.render();
}

/// Drop the outer `<svg …>` / `</svg>` wrapper so a rendered panel can be
/// translated into a larger canvas.
public fn strip_svg(s: string) -> string {
    let gt = 0;
    let i = 0;
    while i < len(s) {
        if s[i] == ">" {
            gt = i;
            i = len(s);
        } else {
            i += 1;
        }
    }
    let out = "";
    i = gt + 1;
    let stop = len(s) - 6;
    while i < stop {
        out = out + s[i];
        i += 1;
    }
    return out;
}

fn col_of(rows: list, j: int) -> list {
    let out = list();
    let i = 0;
    while i < len(rows) {
        out.push(float(rows[i][j]));
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 7. Report — a self-contained HTML gallery
// ---------------------------------------------------------------------------

/// Collects figures into one printable HTML page. SVGs are inlined, so the file
/// works offline, in an email, or in a git repository.
public class Report {
    public let title_: string;
    public let subtitle_: string;
    public let sections: list;

    fn new(title: string, subtitle: string = "") {
        self.title_ = title;
        self.subtitle_ = subtitle;
        self.sections = list();
    }

    public fn add(self, heading: string, svg: string, caption: string = "") -> any {
        self.sections.push(map("heading", heading, "svg", svg, "caption", caption));
        return self;
    }

    public fn size(self) -> int {
        return len(self.sections);
    }

    public fn html(self) -> string {
        let out = "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">";
        out = out + "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">";
        out = out + "<title>" + esc(self.title_) + "</title><style>";
        out = out + "body{margin:0;background:#f4f6f8;color:#1c2733;font-family:" +
              PLOT_FONT + ";}";
        out = out + "header{padding:34px 40px 22px;background:#fff;border-bottom:1px solid #e3e6ea;}";
        out = out + "h1{margin:0 0 6px;font-size:24px;letter-spacing:-.01em;}";
        out = out + ".sub{color:#6b7a88;font-size:13px;}";
        out = out + "main{max-width:1040px;margin:0 auto;padding:26px 20px 60px;}";
        out = out + "section{background:#fff;border:1px solid #e3e6ea;border-radius:10px;";
        out = out + "padding:18px 20px 12px;margin:0 0 20px;}";
        out = out + "h2{margin:0 0 4px;font-size:15px;font-weight:600;}";
        out = out + ".cap{color:#6b7a88;font-size:12px;margin:0 0 12px;}";
        out = out + "svg{max-width:100%;height:auto;display:block;}";
        out = out + "footer{color:#8a97a3;font-size:11px;text-align:center;padding:0 0 40px;}";
        out = out + "@media print{body{background:#fff;}section{break-inside:avoid;border:none;}}";
        out = out + "</style></head><body><header><h1>" + esc(self.title_) + "</h1>";
        out = out + "<div class=\"sub\">" + esc(self.subtitle_) + "</div></header><main>";
        let i = 0;
        while i < len(self.sections) {
            let s = self.sections[i];
            out = out + "<section><h2>" + esc(string(s["heading"])) + "</h2>";
            let cap = string(s["caption"]);
            if cap != "" {
                out = out + "<p class=\"cap\">" + esc(cap) + "</p>";
            }
            out = out + string(s["svg"]) + "</section>";
            i += 1;
        }
        out = out + "</main><footer>generated by ml.plot " + PLOT_VERSION +
              " — " + string(len(self.sections)) + " figures</footer></body></html>";
        return out;
    }

    public fn save(self, path: string) -> string {
        let res = write_file(path, self.html());
        if res.is_err() {
            throw "Report.save: cannot write " + path + ": " + string(res.unwrap_err()) +
                  dir_hint(path);
        }
        return path;
    }
}

// ---------------------------------------------------------------------------
// 8. Terminal fallbacks
// ---------------------------------------------------------------------------

/// Unicode sparkline of a numeric series (8 levels).
public fn sparkline(values) -> string {
    let xs = as_floats(values);
    let blocks = list("\u2581", "\u2582", "\u2583", "\u2584", "\u2585", "\u2586", "\u2587", "\u2588");
    let lo = lo_of(xs);
    let hi = hi_of(xs);
    let span = hi - lo;
    let out = "";
    let i = 0;
    while i < len(xs) {
        let t = 0.0;
        if span > 0.0 {
            t = (float(xs[i]) - lo) / span;
        }
        let k = int(t * 7.0);
        if k < 0 {
            k = 0;
        }
        if k > 7 {
            k = 7;
        }
        out = out + blocks[k];
        i += 1;
    }
    return out;
}

/// ASCII histogram, 40 columns wide by default.
public fn ascii_hist(values, bins: int = 12, width: int = 40) -> string {
    let xs = as_floats(values);
    if len(xs) == 0 {
        return "(empty)";
    }
    let lo = lo_of(xs);
    let hi = hi_of(xs);
    let hc = hist_counts(xs, bins, lo, hi);
    let counts = hc["counts"];
    let peak = max2(1.0, hi_of(counts));
    let out = "";
    let i = 0;
    let cw = float(hc["width"]);
    while i < len(counts) {
        let a = lo + cw * float(i);
        let b = lo + cw * float(i + 1);
        let n = int(float(counts[i]) / peak * float(width));
        let bar = "";
        let k = 0;
        while k < n {
            bar = bar + "#";
            k += 1;
        }
        out = out + u.pad_right(u.fmt_float(a, 2) + "-" + u.fmt_float(b, 2), 16) +
              bar + " " + u.fmt_float(counts[i], 0) + "\n";
        i += 1;
    }
    return out;
}

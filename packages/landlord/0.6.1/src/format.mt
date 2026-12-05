// format.mt — number & table rendering for landlord.
//
// Spid3r's string() on a float prints up to 17 significant digits
// ("0.30000000000000004"), which is terrible for tables. This module provides
// numpy-style fixed-precision float formatting, general-purpose trimming, and
// aligned table rendering used by arrays, Series and DataFrames.
//
// Formatting is implemented with integer digit extraction (no pow/round
// round-trips) so output is stable across the tree/vm/native backends.

public const FMT_NAN: string = "nan";
public const FMT_INF: string = "inf";
public const FMT_NEG_INF: string = "-inf";

// ---------------------------------------------------------------------------
// scalar formatting
// ---------------------------------------------------------------------------

/// Fixed-precision float formatting: fmt_float(2.0) -> "2.0000".
/// Precision 0 rounds to the nearest integer without a decimal point.
public fn fmt_float(v: float, precision: int = 4) -> string {
    if is_nan(v) {
        return FMT_NAN;
    }
    if v == inf() {
        return FMT_INF;
    }
    if v == -inf() {
        return FMT_NEG_INF;
    }
    let neg = v < 0.0;
    let a = v;
    if neg {
        a = -v;
    }
    if a >= 1.0e15 {
        // beyond exact float64 integer rendering — trust string()
        if neg {
            return "-" + string(v);
        }
        return string(v);
    }
    if precision < 0 {
        precision = 0;
    }
    if precision > 17 {
        precision = 17;
    }
    if precision == 0 {
        let r = int(a + 0.5);
        if neg {
            return "-" + string(r);
        }
        return string(r);
    }
    let ip = int(a);
    let frac = a - float(ip);
    // extract `precision` fractional digits
    let digits = list();
    let f = frac;
    let i = 0;
    while i < precision {
        f = f * 10.0;
        let d = floor(f);
        f = f - d;
        digits.push(int(d));
        i += 1;
    }
    // round the last digit if the remainder accumulated past halfway
    if f >= 0.5 {
        let k = precision - 1;
        let carry = true;
        while carry and k >= 0 {
            let d = digits[k] + 1;
            if d >= 10 {
                digits[k] = 0;
                k -= 1;
            } else {
                digits[k] = d;
                carry = false;
            }
        }
        if carry {
            ip += 1;
        }
    }
    let out = string(ip);
    if neg {
        out = "-" + out;
    }
    out = out + ".";
    i = 0;
    while i < precision {
        out = out + string(digits[i]);
        i += 1;
    }
    return out;
}

/// General-purpose float rendering: fixed 6-decimal formatting with trailing
/// zeros and the bare decimal point trimmed ("2.0" -> "2.0", "2.5000" ->
/// "2.5", "3.00000" -> "3.0"). Falls back to string() for very large or very
/// small magnitudes so no information is silently lost.
public fn g6(v: float) -> string {
    if is_nan(v) {
        return FMT_NAN;
    }
    if v == inf() {
        return FMT_INF;
    }
    if v == -inf() {
        return FMT_NEG_INF;
    }
    let a = v;
    if a < 0.0 {
        a = -a;
    }
    if a >= 1.0e15 {
        return string(v);
    }
    if a > 0.0 and a < 1.0e-4 {
        return string(v);
    }
    return trim_float(fmt_float(v, 6));
}

/// Trim trailing zeros from a fixed-precision float string, keeping at least
/// one fractional digit ("2.5000" -> "2.5", "3.0000" -> "3.0").
public fn trim_float(s: string) -> string {
    let dot = -1;
    let n = len(s);
    let i = 0;
    while i < n {
        if s.slice(i, i + 1) == "." {
            dot = i;
        }
        i += 1;
    }
    if dot < 0 {
        return s;
    }
    let end = n;
    while end > dot + 2 {
        if s.slice(end - 1, end) == "0" {
            end -= 1;
        } else {
            break;
        }
    }
    return s.slice(0, end);
}

/// Render any scalar value for display. Floats use g6, null renders as "".
public fn fmt_val(v, na: string = "") -> string {
    if v == null {
        return na;
    }
    if is_float_like(v) {
        return g6(to_float_or(v, nan()));
    }
    return string(v);
}

/// Best-effort float conversion that never throws (nan() on failure).
public fn to_float_or(v, fallback: float) -> float {
    if v == null {
        return fallback;
    }
    try {
        return float(v);
    } catch (_e) {
        return fallback;
    }
}

/// True when v is a real-valued number (float rendering carries a decimal
/// point, nan or inf). Integers render through string() unchanged.
public fn is_float_like(v) -> bool {
    if v == null {
        return false;
    }
    let s = string(v);
    if s == "true" or s == "false" {
        return false;
    }
    if s == "nan" or s == "inf" or s == "-inf" {
        return true;
    }
    if not s.contains(".") {
        return false;
    }
    try {
        float(s);
        return true;
    } catch (_e) {
        return false;
    }
}

/// True when v is any number (int or float). Used for table alignment.
public fn is_number_like(v) -> bool {
    if v == null {
        return false;
    }
    let s = string(v);
    if s == "true" or s == "false" {
        return false;
    }
    if s == "nan" or s == "inf" or s == "-inf" {
        return true;
    }
    try {
        float(s);
        return true;
    } catch (_e) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// table rendering
// ---------------------------------------------------------------------------

/// Render an aligned text table.
///
/// headers: list of column titles.
/// rows:    list of row lists (same arity as headers).
/// aligns:  list of "l" (left) / "r" (right) / "c" (center) per column;
///          missing entries default to "r" for numeric-looking columns and
///          "l" otherwise.
/// na:      rendering for null cells.
public fn table_str(headers: list, rows: list, aligns: list = list(), na: string = "") -> string {
    let ncol = len(headers);
    let widths = list();
    let i = 0;
    while i < ncol {
        let h = string(headers[i]);
        widths.push(len(h));
        i += 1;
    }
    let cells = list();
    let r = 0;
    while r < len(rows) {
        let row = rows[r];
        let rendered = list();
        let c = 0;
        while c < ncol {
            let txt = "";
            if c < len(row) {
                txt = fmt_val(row[c], na);
            }
            if len(txt) > widths[c] {
                widths[c] = len(txt);
            }
            rendered.push(txt);
            c += 1;
        }
        cells.push(rendered);
        r += 1;
    }
    // resolve alignment per column
    let align_final = list();
    i = 0;
    while i < ncol {
        let a = "l";
        if i < len(aligns) {
            if aligns[i] != null {
                a = string(aligns[i]);
            }
        } else {
            a = default_align(headers[i], rows, i);
        }
        align_final.push(a);
        i += 1;
    }
    // header line
    let header_line = pad_row(headers, widths, align_final, ncol);
    let sep = "";
    i = 0;
    while i < ncol {
        if i > 0 {
            sep = sep + "-+-";
        }
        let k = 0;
        while k < widths[i] {
            sep = sep + "-";
            k += 1;
        }
        i += 1;
    }
    let lines = list(header_line, sep);
    r = 0;
    while r < len(cells) {
        lines.push(pad_row(cells[r], widths, align_final, ncol));
        r += 1;
    }
    return lines.join("\n");
}

fn default_align(_header, rows: list, col: int) -> string {
    let numeric = true;
    let seen = false;
    let r = 0;
    while r < len(rows) {
        let row = rows[r];
        if col < len(row) {
            let v = row[col];
            if v != null {
                seen = true;
                if not is_number_like(v) {
                    numeric = false;
                }
            }
        }
        r += 1;
    }
    if seen and numeric {
        return "r";
    }
    return "l";
}

fn pad_row(cells: list, widths: list, aligns: list, ncol: int) -> string {
    let out = "";
    let c = 0;
    while c < ncol {
        if c > 0 {
            out = out + " | ";
        }
        let txt = "";
        if c < len(cells) {
            if cells[c] != null {
                txt = string(cells[c]);
            }
        }
        let w = widths[c];
        let pad = w - len(txt);
        if pad > 0 {
            let blank = "";
            let k = 0;
            while k < pad {
                blank = blank + " ";
                k += 1;
            }
            let a = "l";
            if c < len(aligns) {
                a = string(aligns[c]);
            }
            if a == "r" {
                txt = blank + txt;
            } elif a == "c" {
                let left = int(float(pad) / 2.0);
                let right = pad - left;
                let ls = "";
                let rs = "";
                k = 0;
                while k < left {
                    ls = ls + " ";
                    k += 1;
                }
                k = 0;
                while k < right {
                    rs = rs + " ";
                    k += 1;
                }
                txt = ls + txt + rs;
            } else {
                txt = txt + blank;
            }
        }
        out = out + txt;
        c += 1;
    }
    return out;
}

/// Repeat a string n times.
public fn rep(s: string, n: int) -> string {
    let out = "";
    let i = 0;
    while i < n {
        out = out + s;
        i += 1;
    }
    return out;
}

/// Pad a string on the left with spaces to the given width.
public fn pad_l(s: string, width: int) -> string {
    let pad = width - len(s);
    if pad <= 0 {
        return s;
    }
    return rep(" ", pad) + s;
}

/// Pad a string on the right with spaces to the given width.
public fn pad_r(s: string, width: int) -> string {
    let pad = width - len(s);
    if pad <= 0 {
        return s;
    }
    return s + rep(" ", pad);
}

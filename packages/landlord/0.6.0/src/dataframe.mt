// dataframe.mt — Pandas-style Series & DataFrame for landlord.
//
// A DataFrame stores columns as ordered lists (col_names + cols map), so
// column order is insertion-stable and lookups are O(1). Row labels live in
// `index` and survive filtering/sorting like pandas.
//
// Columns may hold floats, ints, strings, bools and null (missing). Numeric
// reductions skip nulls; joins/groupbys/describe/to_csv round-trip through
// this module.

import "core" as core;
import "format" as fmt;
import "stats" as st;
import "rand" as rnd;
import { NDArray } from "core";

public const DF_VERSION: string = "0.4.0";
public const PRINT_MAX_DF_ROWS: int = 20;

// ---------------------------------------------------------------------------
// dtype inference helpers
// ---------------------------------------------------------------------------

fn infer_col_dtype(values: list) -> string {
    let saw_float = false;
    let saw_int = false;
    let saw_bool = false;
    let saw_str = false;
    let saw_null = false;
    let i = 0;
    while i < len(values) {
        let v = values[i];
        if v == null {
            saw_null = true;
        } else {
            let t = type_of(v);
            if t == "float" {
                saw_float = true;
            } elif t == "int" {
                saw_int = true;
            } elif t == "bool" {
                saw_bool = true;
            } else {
                saw_str = true;
            }
        }
        i += 1;
    }
    if saw_str {
        return "string";
    }
    if saw_float {
        return "float";
    }
    if saw_int {
        return "int";
    }
    if saw_bool {
        return "bool";
    }
    if saw_null {
        return "mixed";
    }
    return "mixed";
}

// ---------------------------------------------------------------------------
// Series
// ---------------------------------------------------------------------------

/// Create a named 1-D column.
public fn series(name: string, values: list) {
    return new Series(name, values, null);
}

public class Series {
    public let name: string;
    public let values: list;
    public let dtype: string;

    fn new(col_name: string, values: list, dtype) {
        self.name = col_name;
        self.values = values;
        let dt = dtype;
        if dt == null {
            dt = infer_col_dtype(values);
        }
        self.dtype = dt;
    }

    public fn len(self) -> int {
        return len(self.values);
    }

    public fn get(self, i: int) {
        let n = len(self.values);
        let ix = i;
        if ix < 0 {
            ix += n;
        }
        if ix < 0 {
            throw "Series.get: index out of range";
        }
        if ix >= n {
            throw "Series.get: index out of range";
        }
        return self.values[ix];
    }

    public fn isna(self, i: int) -> bool {
        let v = self.get(i);
        if v == null {
            return true;
        }
        if self.dtype == "float" {
            if is_nan(v) {
                return true;
            }
        }
        return false;
    }

    public fn head(self, n: int = 5) {
        return new Series(self.name, slice_list(self.values, 0, n), self.dtype);
    }

    public fn tail(self, n: int = 5) {
        let m = len(self.values);
        let start = m - n;
        if start < 0 {
            start = 0;
        }
        return new Series(self.name, slice_list(self.values, start, m), self.dtype);
    }

    public fn fill_na(self, value) {
        let out = list();
        let i = 0;
        while i < len(self.values) {
            let v = self.values[i];
            if v == null {
                out.push(value);
            } elif self.dtype == "float" {
                if is_nan(v) {
                    out.push(value);
                } else {
                    out.push(v);
                }
            } else {
                out.push(v);
            }
            i += 1;
        }
        return new Series(self.name, out, self.dtype);
    }

    public fn to_list(self) -> list {
        return core.copy_list(self.values);
    }

    public fn map(self, fn_1) {
        let out = list();
        let i = 0;
        while i < len(self.values) {
            out.push(fn_1(self.values[i]));
            i += 1;
        }
        return new Series(self.name, out, null);
    }

    /// Keep values where fn_1(v) is truthy.
    public fn filter(self, fn_1) {
        let out = list();
        let i = 0;
        while i < len(self.values) {
            let v = self.values[i];
            if core.truthy(fn_1(v)) {
                out.push(v);
            }
            i += 1;
        }
        return new Series(self.name, out, null);
    }

    public fn sorted_by_value(self, descending: bool = false) {
        let pairs = list();
        let i = 0;
        while i < len(self.values) {
            pairs.push(list(self.values[i], i));
            i += 1;
        }
        let desc = descending;
        let sp = pairs.sorted_by(fn(p, q) {
            return cmp_any(p[0], q[0], desc, p[1], q[1]);
        });
        let out = list();
        let i2 = 0;
        while i2 < len(sp) {
            out.push(sp[i2][0]);
            i2 += 1;
        }
        return new Series(self.name, out, self.dtype);
    }

    /// Distinct values (first-seen order).
    public fn unique(self) -> list {
        let seen = map();
        let out = list();
        let i = 0;
        while i < len(self.values) {
            let k = value_key(self.values[i]);
            if not seen.has(k) {
                seen.set(k, true);
                out.push(self.values[i]);
            }
            i += 1;
        }
        return out;
    }

    /// ok(map("values", list, "counts", list)) in first-seen order.
    public fn value_counts(self) {
        let seen = map();
        let vals = list();
        let counts = list();
        let i = 0;
        while i < len(self.values) {
            let k = value_key(self.values[i]);
            if seen.has(k) {
                let ix = seen[k];
                counts[ix] = counts[ix] + 1;
            } else {
                seen.set(k, len(vals));
                vals.push(self.values[i]);
                counts.push(1);
            }
            i += 1;
        }
        return ok(map("values", vals, "counts", counts));
    }

    // numeric reductions (null/nan skipped; empty -> null)
    public fn sum(self) {
        return num_reduce(self, 1);
    }

    public fn mean(self) {
        return num_reduce(self, 2);
    }

    public fn min(self) {
        return num_reduce(self, 3);
    }

    public fn max(self) {
        return num_reduce(self, 4);
    }

    public fn std(self, ddof: int = 1) {
        let nums = numeric_values(self);
        if len(nums) == 0 {
            return null;
        }
        let arr = new NDArray(list(len(nums)), nums, "float");
        return st.std(arr, ddof);
    }

    public fn str(self, precision: int = 4) -> string {
        let shown = list();
        let n = len(self.values);
        let cap = 30;
        let i = 0;
        while i < n {
            if i == cap {
                if n > cap + 3 {
                    shown.push("...");
                    i = n - 3;
                    continue;
                }
            }
            shown.push(df_val(self.values[i], precision, "NA"));
            i += 1;
        }
        let head_line = "Series '" + self.name + "' (" + self.dtype + ", " + string(n) + " values)";
        return head_line + "\n" + shown.join(", ");
    }

    /// String operations: contains, starts_with, ends_with, upper, lower,
    /// trim, replace, length, split.
    public fn text(self) {
        return new StrAccessor(self);
    }

    /// Deep copy of the column.
    public fn copy(self) {
        return new Series(self.name, core.copy_list(self.values), self.dtype);
    }

    /// Average ranks (1-based, ties share the mean rank). Nulls stay null.
    public fn rank(self, descending: bool = false) {
        let n = len(self.values);
        let order = list();
        let i = 0;
        while i < n {
            order.push(i);
            i += 1;
        }
        let desc = descending;
        let sorted = order.sorted_by(fn(a, b) {
            return cmp_any(self.values[a], self.values[b], desc, a, b);
        });
        let out = list();
        i = 0;
        while i < n {
            out.push(null);
            i += 1;
        }
        let k = 0;
        while k < n {
            let start = k;
            let v = self.values[sorted[k]];
            let j = k + 1;
            while j < n {
                if cmp_any_raw(self.values[sorted[j]], v) != 0 {
                    break;
                }
                j += 1;
            }
            // ranks start+1 .. j share the average
            let avg = float(start + j + 1) / 2.0;
            let r = start;
            while r < j {
                out[sorted[r]] = avg;
                r += 1;
            }
            k = j;
        }
        // nulls are not ranked
        i = 0;
        while i < n {
            if self.values[i] == null {
                out[i] = null;
            }
            i += 1;
        }
        return new Series(self.name, out, "float");
    }

    /// Rolling window aggregate along the rows.
    ///
    ///   agg          "mean" | "sum" | "min" | "max" | "std" | "count"
    ///   min_periods  valid values required (default: the window size)
    ///   center       centre the window on the row instead of trailing it
    ///
    /// Nulls inside the window are skipped; a row is null when fewer than
    /// min_periods valid values fall in its window.
    public fn rolling(self, window: int, agg: string = "mean", min_periods = null, center: bool = false) {
        if window <= 0 {
            throw "rolling: window must be positive";
        }
        let minp = min_periods;
        if minp == null {
            minp = window;
        }
        if minp < 1 {
            throw "rolling: min_periods must be at least 1";
        }
        let n = len(self.values);
        let vals = list();
        let i = 0;
        while i < n {
            let v = self.values[i];
            if v == null {
                vals.push(null);
            } elif type_of(v) == "float" {
                if is_nan(v) {
                    vals.push(null);
                } else {
                    vals.push(v);
                }
            } elif type_of(v) == "int" {
                vals.push(float(v));
            } elif type_of(v) == "bool" {
                if v {
                    vals.push(1.0);
                } else {
                    vals.push(0.0);
                }
            } else {
                vals.push(null);
            }
            i += 1;
        }
        let out = list();
        i = 0;
        while i < n {
            let lo = 0;
            let hi = 0;
            if center {
                lo = i - window / 2;
                hi = lo + window - 1;
            } else {
                lo = i - window + 1;
                hi = i;
            }
            if lo < 0 {
                lo = 0;
            }
            if hi > n - 1 {
                hi = n - 1;
            }
            let buf = list();
            let j = lo;
            while j <= hi {
                let v = vals[j];
                if v != null {
                    buf.push(v);
                }
                j += 1;
            }
            if len(buf) < minp {
                out.push(null);
            } else {
                out.push(agg_window(buf, agg));
            }
            i += 1;
        }
        return new Series(self.name, out, "float");
    }

    /// Expanding window: aggregate every value from the first row up to this
    /// one. `min_periods` defaults to 1.
    public fn expanding(self, agg: string = "mean", min_periods: int = 1) {
        if min_periods < 1 {
            throw "expanding: min_periods must be at least 1";
        }
        let n = len(self.values);
        let buf = list();
        let out = list();
        let i = 0;
        while i < n {
            let v = self.values[i];
            if v != null {
                if type_of(v) == "float" {
                    if not is_nan(v) {
                        buf.push(v);
                    }
                } elif type_of(v) == "int" {
                    buf.push(float(v));
                } elif type_of(v) == "bool" {
                    if v {
                        buf.push(1.0);
                    } else {
                        buf.push(0.0);
                    }
                }
            }
            if len(buf) < min_periods {
                out.push(null);
            } else {
                out.push(agg_window(buf, agg));
            }
            i += 1;
        }
        return new Series(self.name, out, "float");
    }

    /// Exponentially weighted mean with span `span` (pandas adjust = true).
    public fn ewm(self, span: int, min_periods: int = 1) {
        if span <= 0 {
            throw "ewm: span must be positive";
        }
        let alpha = 2.0 / (float(span) + 1.0);
        let n = len(self.values);
        let out = list();
        let acc = 0.0;
        let seen = 0;
        let i = 0;
        while i < n {
            let v = self.values[i];
            let f = nan();
            if v != null {
                if type_of(v) == "float" {
                    f = v;
                } elif type_of(v) == "int" {
                    f = float(v);
                } elif type_of(v) == "bool" {
                    if v {
                        f = 1.0;
                    } else {
                        f = 0.0;
                    }
                }
            }
            if not is_nan(f) {
                seen += 1;
                if seen == 1 {
                    acc = f;
                } else {
                    acc = (1.0 - alpha) * acc + alpha * f;
                }
            }
            if seen >= min_periods {
                out.push(acc);
            } else {
                out.push(null);
            }
            i += 1;
        }
        return new Series(self.name, out, "float");
    }
}

/// Vectorised string operations on a Series, reached via `series.text()`.
public class StrAccessor {
    public let s;

    fn new(s) {
        self.s = s;
    }

    fn wrap(self, vals: list, dtype: string) {
        return new Series(self.s.name, vals, dtype);
    }

    /// True where the value contains `pat`.
    public fn contains(self, pat: string) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(false);
            } else {
                out.push(string(v).contains(pat));
            }
            i += 1;
        }
        return self.wrap(out, "bool");
    }

    public fn starts_with(self, pat: string) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(false);
            } else {
                out.push(string(v).starts_with(pat));
            }
            i += 1;
        }
        return self.wrap(out, "bool");
    }

    public fn ends_with(self, pat: string) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(false);
            } else {
                out.push(string(v).ends_with(pat));
            }
            i += 1;
        }
        return self.wrap(out, "bool");
    }

    public fn upper(self) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(null);
            } else {
                out.push(string(v).upper());
            }
            i += 1;
        }
        return self.wrap(out, "string");
    }

    public fn lower(self) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(null);
            } else {
                out.push(string(v).lower());
            }
            i += 1;
        }
        return self.wrap(out, "string");
    }

    public fn trim(self) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(null);
            } else {
                out.push(string(v).trim());
            }
            i += 1;
        }
        return self.wrap(out, "string");
    }

    public fn replace(self, old: string, replacement: string) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(null);
            } else {
                out.push(string(v).replace(old, replacement));
            }
            i += 1;
        }
        return self.wrap(out, "string");
    }

    /// Character length of each value.
    public fn length(self) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(null);
            } else {
                out.push(len(string(v)));
            }
            i += 1;
        }
        return self.wrap(out, "int");
    }

    /// Split each value on `sep`; the result holds lists.
    public fn split(self, sep: string) {
        let out = list();
        let i = 0;
        while i < len(self.s.values) {
            let v = self.s.values[i];
            if v == null {
                out.push(null);
            } else {
                out.push(string(v).split(sep));
            }
            i += 1;
        }
        return self.wrap(out, "string");
    }
}

fn agg_window(buf: list, agg: string) -> float {
    let arr = new NDArray(list(len(buf)), core.copy_list(buf), "float");
    if agg == "mean" {
        return st.mean(arr, null);
    }
    if agg == "sum" {
        return st.sum(arr, null);
    }
    if agg == "min" {
        return st.min(arr, null);
    }
    if agg == "max" {
        return st.max(arr, null);
    }
    if agg == "std" {
        return st.std(arr, 1);
    }
    if agg == "count" {
        return float(len(buf));
    }
    throw "rolling: unknown agg '" + agg + "' (mean/sum/min/max/std)";
}

fn num_reduce(s, mode: int) {
    let nums = numeric_values(s);
    if len(nums) == 0 {
        return null;
    }
    let arr = new NDArray(list(len(nums)), nums, "float");
    if mode == 1 {
        return st.sum(arr, null);
    }
    if mode == 2 {
        return st.mean(arr, null);
    }
    if mode == 3 {
        return st.min(arr, null);
    }
    return st.max(arr, null);
}

fn numeric_values(s) {
    let out = list();
    let i = 0;
    while i < len(s.values) {
        let v = s.values[i];
        if v == null {
            i += 1;
            continue;
        }
        if s.dtype == "float" {
            if is_nan(v) {
                i += 1;
                continue;
            }
        }
        if type_of(v) == "float" {
            out.push(v);
        } elif type_of(v) == "int" {
            out.push(float(v));
        } elif type_of(v) == "bool" {
            if v {
                out.push(1.0);
            } else {
                out.push(0.0);
            }
        }
        i += 1;
    }
    return out;
}

fn slice_list(xs: list, start: int, end: int) -> list {
    let out = list();
    let i = start;
    while i < end {
        out.push(xs[i]);
        i += 1;
    }
    return out;
}

fn value_key(v) -> string {
    if v == null {
        return "\u{0}null";
    }
    let t = type_of(v);
    if t == "float" {
        if is_nan(v) {
            return "\u{0}nan";
        }
        return "\u{0}f" + string(v);
    }
    if t == "int" {
        return "\u{0}i" + string(v);
    }
    if t == "bool" {
        if v {
            return "\u{0}btrue";
        }
        return "\u{0}bfalse";
    }
    return "\u{0}s" + string(v);
}

/// Comparison for any two scalar values (numbers numerically, strings
/// lexically, booleans false < true, null first).
fn cmp_any(x, y, desc: bool, ix: int, iy: int) -> int {
    let r = cmp_any_raw(x, y);
    if r != 0 {
        if desc {
            return -r;
        }
        return r;
    }
    if ix < iy {
        return -1;
    }
    if ix > iy {
        return 1;
    }
    return 0;
}

fn cmp_any_raw(x, y) -> int {
    if x == null {
        if y == null {
            return 0;
        }
        return -1;
    }
    if y == null {
        return 1;
    }
    let tx = type_of(x);
    let ty = type_of(y);
    let x_num = tx == "float" or tx == "int";
    let y_num = ty == "float" or ty == "int";
    if x_num {
        if y_num {
            let xf = float(x);
            let yf = float(y);
            if xf < yf {
                return -1;
            }
            if xf > yf {
                return 1;
            }
            return 0;
        }
        return -1;
    }
    if y_num {
        return 1;
    }
    if tx == "string" {
        if ty == "string" {
            let sx = string(x);
            let sy = string(y);
            if sx < sy {
                return -1;
            }
            if sx > sy {
                return 1;
            }
            return 0;
        }
        return -1;
    }
    // bools
    let bx = 0;
    if x == true {
        bx = 1;
    }
    let by = 0;
    if y == true {
        by = 1;
    }
    if bx < by {
        return -1;
    }
    if bx > by {
        return 1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// DataFrame
// ---------------------------------------------------------------------------

/// Build a DataFrame from a map of column name -> values list (insertion
/// order of map keys is preserved) or from (headers, rows).
public fn dataframe(source) {
    let names = list();
    let cols = map();
    let n = -1;
    if type_of(source) == "map" {
        let ks = source.keys();
        let i = 0;
        while i < len(ks) {
            let name = string(ks[i]);
            let vals = source[name];
            if type_of(vals) != "list" {
                throw "dataframe: column '" + name + "' must be a list";
            }
            if n < 0 {
                n = len(vals);
            } else {
                if len(vals) != n {
                    throw "dataframe: column '" + name + "' has " + string(len(vals)) + " values, expected " + string(n);
                }
            }
            names.push(name);
            cols.set(name, core.copy_list(vals));
            i += 1;
        }
    } else {
        // (headers, rows)
        let headers = source[0];
        let rows = source[1];
        let i = 0;
        while i < len(headers) {
            let name = string(headers[i]);
            names.push(name);
            cols.set(name, list());
            i += 1;
        }
        if n < 0 {
            n = len(rows);
        }
        let r = 0;
        while r < len(rows) {
            let row = rows[r];
            if len(row) != len(headers) {
                throw "dataframe: row " + string(r) + " has " + string(len(row)) + " fields, expected " + string(len(headers));
            }
            let c = 0;
            while c < len(headers) {
                cols[string(headers[c])].push(row[c]);
                c += 1;
            }
            r += 1;
        }
    }
    let index = list();
    let i2 = 0;
    while i2 < n {
        index.push(i2);
        i2 += 1;
    }
    return new DataFrame(names, cols, index);
}

// Split CSV text into rows of raw string cells (RFC-4180 quoting).
fn parse_csv_text(text: string, sep: string) -> list {
    let rows = list();
    let row = list();
    let cell = "";
    let in_quotes = false;
    let i = 0;
    let n = len(text);
    while i < n {
        let ch = text.slice(i, i + 1);
        if in_quotes {
            if ch == "\"" {
                let nxt = "";
                if i + 1 < n {
                    nxt = text.slice(i + 1, i + 2);
                }
                if nxt == "\"" {
                    cell = cell + "\"";
                    i += 1;
                } else {
                    in_quotes = false;
                }
            } else {
                cell = cell + ch;
            }
        } else {
            if ch == "\"" {
                in_quotes = true;
            } elif ch == sep {
                row.push(cell);
                cell = "";
            } elif ch == "\n" {
                row.push(cell);
                let blank = false;
                if len(row) == 1 {
                    if len(string(row[0]).trim()) == 0 {
                        blank = true;
                    }
                }
                if not blank {
                    rows.push(row);
                }
                row = list();
                cell = "";
            } elif ch == "\r" {
                // swallowed; the \n terminator handles the line
            } else {
                cell = cell + ch;
            }
        }
        i += 1;
    }
    if len(cell) > 0 or len(row) > 0 {
        row.push(cell);
        let blank2 = false;
        if len(row) == 1 {
            if len(string(row[0]).trim()) == 0 {
                blank2 = true;
            }
        }
        if not blank2 {
            rows.push(row);
        }
    }
    return rows;
}

// Force every column of a frame to one dtype.
fn cast_frame(df, dtype: string) -> DataFrame {
    let names = core.copy_list(df.col_names);
    let cols = map();
    let c = 0;
    while c < len(names) {
        let name = names[c];
        let vals = df.cols[name];
        let out = list();
        let i = 0;
        while i < len(vals) {
            let v = vals[i];
            if v == null {
                out.push(null);
            } elif dtype == "float" {
                out.push(core.to_float_safe(v));
            } elif dtype == "int" {
                out.push(int(core.to_float_safe(v)));
            } elif dtype == "string" {
                out.push(string(v));
            } else {
                throw "read_csv_df: dtype must be float, int or string";
            }
            i += 1;
        }
        cols.set(name, out);
        c += 1;
    }
    return new DataFrame(names, cols, core.copy_list(df.index));
}

/// DataFrame from CSV.
///
///   sep        field separator (single character, default ",")
///   header     false generates c0, c1, ... as column names
///   dtype      force every column to "float" / "int" / "string"
///   na_values  extra strings treated as missing (empty is always missing)
///   skiprows   number of leading lines to drop before the header
///   nrows      read at most this many data rows
public fn read_csv_df(path: string, sep: string = ",", header: bool = true, dtype = null, na_values = null, skiprows: int = 0, nrows = null) {
    if len(sep) != 1 {
        return err("read_csv_df: sep must be a single character");
    }
    let res = read_file(path);
    if res.is_err() {
        return err("cannot read " + path + ": " + string(res.unwrap_err()));
    }
    let text = string(res.unwrap());
    let raw = parse_csv_text(text, sep);
    let start = skiprows;
    if start < 0 {
        start = 0;
    }
    if start >= len(raw) {
        return err("read_csv_df: skiprows (" + string(skiprows) + ") leaves no rows");
    }
    let body = list();
    let i = start;
    while i < len(raw) {
        body.push(raw[i]);
        i += 1;
    }
    if len(body) == 0 {
        return err("read_csv_df: no data rows");
    }
    let headers = list();
    let first = 0;
    if header {
        let h = body[0];
        let c = 0;
        while c < len(h) {
            headers.push(string(h[c]).trim());
            c += 1;
        }
        first = 1;
    } else {
        let c = 0;
        while c < len(body[0]) {
            headers.push("c" + string(c));
            c += 1;
        }
    }
    if len(headers) == 0 {
        return err("read_csv_df: no columns found");
    }
    let na = map();
    na.set("", true);
    if na_values != null {
        let k = 0;
        while k < len(na_values) {
            na.set(string(na_values[k]).trim(), true);
            k += 1;
        }
    }
    let rows_out = list();
    i = first;
    while i < len(body) {
        if nrows != null {
            if len(rows_out) >= nrows {
                break;
            }
        }
        let row = body[i];
        if len(row) != len(headers) {
            return err("read_csv_df: row " + string(i - first + 1) + " has " + string(len(row)) + " fields, expected " + string(len(headers)));
        }
        let trow = list();
        let c = 0;
        while c < len(row) {
            let cell = string(row[c]).trim();
            if na.has(cell) {
                trow.push(null);
            } else {
                trow.push(csv_cell(cell));
            }
            c += 1;
        }
        rows_out.push(trow);
        i += 1;
    }
    let frame = dataframe(list(headers, rows_out));
    if dtype != null {
        frame = cast_frame(frame, string(dtype));
    }
    return ok(frame);
}

/// "" -> null, int-looking -> int, float-looking -> float, true/false -> bool.
fn csv_cell(s) {
    if s == null {
        return null;
    }
    let t = string(s).trim();
    if len(t) == 0 {
        return null;
    }
    if t == "true" {
        return true;
    }
    if t == "false" {
        return false;
    }
    if t == "nan" {
        return nan();
    }
    if t == "inf" {
        return inf();
    }
    if t == "-inf" {
        return -inf();
    }
    try {
        return int(t);
    } catch (_e) {}
    try {
        return float(t);
    } catch (_e) {}
    return string(s);
}

/// Normalise a key argument (string or list of strings) into a list.
fn key_list(x) -> list {
    let out = list();
    if type_of(x) == "list" {
        let i = 0;
        while i < len(x) {
            out.push(string(x[i]));
            i += 1;
        }
    } else {
        out.push(string(x));
    }
    return out;
}

/// Composite join key of one row over the given key columns.
fn join_keys(df, keys: list, row_i: int) -> string {
    let parts = list();
    let k = 0;
    while k < len(keys) {
        parts.push(value_key(df.cols[keys[k]][row_i]));
        k += 1;
    }
    return parts.join("\u{1}");
}

/// Distinct values of a column, sorted with the package's total order.
/// Distinct values in first-seen order (no sorting).
fn seen_values(vals: list) -> list {
    let seen = map();
    let out = list();
    let i = 0;
    while i < len(vals) {
        let k = value_key(vals[i]);
        if not seen.has(k) {
            seen.set(k, true);
            out.push(vals[i]);
        }
        i += 1;
    }
    return out;
}

fn unique_values(vals: list) -> list {
    let seen = map();
    let out = list();
    let i = 0;
    while i < len(vals) {
        let k = value_key(vals[i]);
        if not seen.has(k) {
            seen.set(k, true);
            out.push(vals[i]);
        }
        i += 1;
    }
    return out.sorted_by(fn(a, b) {
        return cmp_any_raw(a, b);
    });
}

/// Built-in aggregate by name for a list of values.
fn agg_values(vals: list, agg: string) {
    if agg == "count" {
        return len(vals);
    }
    if agg == "first" {
        if len(vals) == 0 {
            return null;
        }
        return vals[0];
    }
    if agg == "last" {
        if len(vals) == 0 {
            return null;
        }
        return vals[len(vals) - 1];
    }
    if len(vals) == 0 {
        return null;
    }
    let nums = list();
    let i = 0;
    while i < len(vals) {
        let v = vals[i];
        if type_of(v) == "float" {
            nums.push(v);
        } elif type_of(v) == "int" {
            nums.push(float(v));
        } elif type_of(v) == "bool" {
            if v {
                nums.push(1.0);
            } else {
                nums.push(0.0);
            }
        }
        i += 1;
    }
    if len(nums) == 0 {
        return null;
    }
    let arr = new NDArray(list(len(nums)), nums, "float");
    if agg == "mean" {
        return st.mean(arr, null);
    }
    if agg == "sum" {
        return st.sum(arr, null);
    }
    if agg == "min" {
        return st.min(arr, null);
    }
    if agg == "max" {
        return st.max(arr, null);
    }
    if agg == "std" {
        return st.std(arr, 1);
    }
    if agg == "median" {
        return st.median(arr);
    }
    throw "aggregate: unknown agg '" + agg + "'";
}

/// Aggregate a bucket of values by name (mean/sum/count/min/max/median).
fn aggregate_values(vals: list, agg: string) {
    if agg == "count" {
        return len(vals);
    }
    let nums = list();
    let i = 0;
    while i < len(vals) {
        let v = vals[i];
        if v != null {
            if type_of(v) == "float" {
                if not is_nan(v) {
                    nums.push(v);
                }
            } elif type_of(v) == "int" {
                nums.push(float(v));
            } elif type_of(v) == "bool" {
                if v {
                    nums.push(1.0);
                } else {
                    nums.push(0.0);
                }
            }
        }
        i += 1;
    }
    if len(nums) == 0 {
        return null;
    }
    let arr = new NDArray(list(len(nums)), nums, "float");
    if agg == "mean" {
        return st.mean(arr, null);
    }
    if agg == "sum" {
        return st.sum(arr, null);
    }
    if agg == "min" {
        return st.min(arr, null);
    }
    if agg == "max" {
        return st.max(arr, null);
    }
    if agg == "median" {
        return st.median(arr);
    }
    throw "pivot_table: unknown agg '" + agg + "' (mean/sum/count/min/max/median)";
}

public class DataFrame {
    public let col_names: list;
    public let cols: map;
    public let index: list;

    fn new(names: list, cols: map, index: list) {
        self.col_names = names;
        self.cols = cols;
        self.index = index;
    }

    /// Deep copy: every column gets its own list, so in-place edits
    /// (set_col, assign, drop_col, rename_col) cannot leak into the original.
    public fn copy(self) {
        let cols = map();
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            cols.set(name, core.copy_list(self.cols[name]));
            c += 1;
        }
        return new DataFrame(core.copy_list(self.col_names), cols, core.copy_list(self.index));
    }

    public fn row_count(self) -> int {
        return len(self.index);
    }

    public fn col_count(self) -> int {
        return len(self.col_names);
    }

    public fn shape(self) -> list {
        return list(self.row_count(), self.col_count());
    }

    public fn has_col(self, name: string) -> bool {
        return self.cols.has(name);
    }

    /// Column as a Series.
    public fn col(self, name: string) {
        if not self.cols.has(name) {
            throw "DataFrame: no column named '" + name + "'";
        }
        return new Series(name, self.cols[name], null);
    }

    /// Add or replace a column with a list or Series.
    public fn set_col(self, name: string, values) {
        let vals = values;
        if type_of(vals) == "Series" {
            vals = vals.to_list();
        }
        if type_of(vals) != "list" {
            throw "set_col: values must be a list or Series";
        }
        if len(vals) != self.row_count() {
            throw "set_col: expected " + string(self.row_count()) + " values, got " + string(len(vals));
        }
        if not self.cols.has(name) {
            self.col_names.push(name);
        }
        self.cols.set(name, core.copy_list(vals));
        return self;
    }

    /// Compute a new column from each row map: fn(row_map) -> value.
    public fn assign(self, name: string, fn_1) {
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            vals.push(fn_1(self.irow(i)));
            i += 1;
        }
        return self.set_col(name, vals);
    }

    public fn drop_col(self, name: string) {
        if not self.cols.has(name) {
            throw "drop_col: no column named '" + name + "'";
        }
        self.cols.remove(name);
        let names = list();
        let i = 0;
        while i < len(self.col_names) {
            if self.col_names[i] != name {
                names.push(self.col_names[i]);
            }
            i += 1;
        }
        self.col_names = names;
        return self;
    }

    public fn rename_col(self, old_name: string, new_name: string) {
        if not self.cols.has(old_name) {
            throw "rename_col: no column named '" + old_name + "'";
        }
        if self.cols.has(new_name) {
            throw "rename_col: column '" + new_name + "' already exists";
        }
        let vals = self.cols[old_name];
        self.cols.remove(old_name);
        self.cols.set(new_name, vals);
        let i = 0;
        while i < len(self.col_names) {
            if self.col_names[i] == old_name {
                self.col_names[i] = new_name;
            }
            i += 1;
        }
        return self;
    }

    /// Value at (row position, column name).
    public fn at(self, row_i: int, col_name: string) {
        if not self.cols.has(col_name) {
            throw "at: no column named '" + col_name + "'";
        }
        let n = self.row_count();
        let ix = row_i;
        if ix < 0 {
            ix += n;
        }
        if ix < 0 {
            if ix >= n {
                throw "at: row index out of range";
            }
        }
        if ix >= n {
            throw "at: row index out of range";
        }
        return self.cols[col_name][ix];
    }

    /// Row as a map {column: value}.
    public fn irow(self, row_i: int) -> map {
        let n = self.row_count();
        let ix = row_i;
        if ix < 0 {
            ix += n;
        }
        if ix < 0 {
            if ix >= n {
                throw "irow: row index out of range";
            }
        }
        if ix >= n {
            throw "irow: row index out of range";
        }
        let row = map();
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            row.set(name, self.cols[name][ix]);
            c += 1;
        }
        return row;
    }

    /// All rows as list of maps.
    public fn rows(self) -> list {
        let out = list();
        let i = 0;
        while i < self.row_count() {
            out.push(self.irow(i));
            i += 1;
        }
        return out;
    }

    /// Raw row values (list of lists, column order).
    public fn row_values(self) -> list {
        let out = list();
        let i = 0;
        while i < self.row_count() {
            let row = list();
            let c = 0;
            while c < len(self.col_names) {
                row.push(self.cols[self.col_names[c]][i]);
                c += 1;
            }
            out.push(row);
            i += 1;
        }
        return out;
    }

    public fn head(self, n: int = 5) {
        return self.take(0, n);
    }

    public fn tail(self, n: int = 5) {
        let m = self.row_count();
        return self.take(m - n, m);
    }

    fn take(self, start: int, end: int) {
        let m = self.row_count();
        let s = start;
        let e = end;
        if s < 0 {
            s = 0;
        }
        if e > m {
            e = m;
        }
        if s > e {
            s = e;
        }
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            let name = names[c];
            cols.set(name, slice_list(self.cols[name], s, e));
            c += 1;
        }
        let index = slice_list(self.index, s, e);
        return new DataFrame(names, cols, index);
    }

    /// Keep rows where fn_1(row_map) is truthy. Index labels are preserved.
    public fn filter_rows(self, fn_1) {
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            cols.set(names[c], list());
            c += 1;
        }
        let index = list();
        let i = 0;
        while i < self.row_count() {
            if core.truthy(fn_1(self.irow(i))) {
                let c2 = 0;
                while c2 < len(names) {
                    cols[names[c2]].push(self.cols[names[c2]][i]);
                    c2 += 1;
                }
                index.push(self.index[i]);
            }
            i += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// Keep rows where column `col` is truthy / true.
    public fn query(self, col_name: string) {
        return self.filter_rows(fn(row) {
            return core.truthy(row[col_name]);
        });
    }

    /// Sort rows by column values (stable). Index labels follow their rows.
    public fn sort_values(self, col_name: string, descending: bool = false) {
        if not self.cols.has(col_name) {
            throw "sort_values: no column named '" + col_name + "'";
        }
        let pairs = list();
        let i = 0;
        while i < self.row_count() {
            pairs.push(list(self.cols[col_name][i], i));
            i += 1;
        }
        let desc = descending;
        let sp = pairs.sorted_by(fn(p, q) {
            return cmp_any(p[0], q[0], desc, p[1], q[1]);
        });
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            cols.set(names[c], list());
            c += 1;
        }
        let index = list();
        let r = 0;
        while r < len(sp) {
            let src = sp[r][1];
            let c2 = 0;
            while c2 < len(names) {
                cols[names[c2]].push(self.cols[names[c2]][src]);
                c2 += 1;
            }
            index.push(self.index[src]);
            r += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// New frame with the given columns only.
    public fn select_cols(self, names: list) {
        let out_names = list();
        let cols = map();
        let i = 0;
        while i < len(names) {
            let name = string(names[i]);
            if not self.cols.has(name) {
                throw "select_cols: no column named '" + name + "'";
            }
            out_names.push(name);
            cols.set(name, core.copy_list(self.cols[name]));
            i += 1;
        }
        return new DataFrame(out_names, cols, core.copy_list(self.index));
    }

    /// Drop rows where any column is null/nan (or only the given columns).
    public fn drop_na(self, subset) {
        let names = list();
        if subset == null {
            names = core.copy_list(self.col_names);
        } else {
            let i = 0;
            while i < len(subset) {
                let name = string(subset[i]);
                if not self.cols.has(name) {
                    throw "drop_na: no column named '" + name + "'";
                }
                names.push(name);
                i += 1;
            }
        }
        return self.filter_rows(fn(row) {
            let keep = true;
            let c = 0;
            while c < len(names) {
                let v = row[names[c]];
                if v == null {
                    keep = false;
                } elif is_nan_checked(v) {
                    keep = false;
                }
                c += 1;
            }
            return keep;
        });
    }

    /// Replace null/nan in the given columns (all columns when subset null).
    public fn fill_na(self, value, subset) {
        let names = list();
        if subset == null {
            names = core.copy_list(self.col_names);
        } else {
            let i = 0;
            while i < len(subset) {
                names.push(string(subset[i]));
                i += 1;
            }
        }
        let out_names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(out_names) {
            let name = out_names[c];
            let is_target = false;
            let k = 0;
            while k < len(names) {
                if names[k] == name {
                    is_target = true;
                }
                k += 1;
            }
            if is_target {
                let vals = list();
                let i2 = 0;
                while i2 < self.row_count() {
                    let v = self.cols[name][i2];
                    if v == null {
                        vals.push(value);
                    } elif is_nan_checked(v) {
                        vals.push(value);
                    } else {
                        vals.push(v);
                    }
                    i2 += 1;
                }
                cols.set(name, vals);
            } else {
                cols.set(name, core.copy_list(self.cols[name]));
            }
            c += 1;
        }
        return new DataFrame(out_names, cols, core.copy_list(self.index));
    }

    /// Boolean missing-mask frame (one bool column per column).
    public fn is_na(self) {
        let out_names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(out_names) {
            let name = out_names[c];
            let vals = list();
            let i = 0;
            while i < self.row_count() {
                let v = self.cols[name][i];
                if v == null {
                    vals.push(true);
                } elif is_nan_checked(v) {
                    vals.push(true);
                } else {
                    vals.push(false);
                }
                i += 1;
            }
            cols.set(name, vals);
            c += 1;
        }
        return new DataFrame(out_names, cols, core.copy_list(self.index));
    }

    /// Group rows by a column and aggregate with fn(row_map) per group
    /// (rows of the group feed fn; fn returns one value). Returns a frame
    /// with the group key plus one column per agg entry.
    public fn groupby(self, col_name: string, aggs: map) {
        if not self.cols.has(col_name) {
            throw "groupby: no column named '" + col_name + "'";
        }
        let groups = map();   // key -> list of row indices
        let key_order = list();
        let i = 0;
        while i < self.row_count() {
            let k = value_key(self.cols[col_name][i]);
            if groups.has(k) {
                groups[k].push(i);
            } else {
                groups.set(k, list(i));
                key_order.push(k);
            }
            i += 1;
        }
        // sort groups by key value for deterministic output
        let sorted_keys = key_order.sorted_by(fn(a, b) {
            if a < b {
                return -1;
            }
            if a > b {
                return 1;
            }
            return 0;
        });
        let out_names = list(col_name);
        let agg_names = aggs.keys();
        let a = 0;
        while a < len(agg_names) {
            out_names.push(string(agg_names[a]));
            a += 1;
        }
        let out_cols = map();
        let c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let g = 0;
        while g < len(sorted_keys) {
            let k = sorted_keys[g];
            let idxs = groups[k];
            // key column: original value of the first row in the group
            out_cols[col_name].push(self.cols[col_name][idxs[0]]);
            let a2 = 0;
            while a2 < len(agg_names) {
                let agg_name = string(agg_names[a2]);
                let fn_1 = aggs[agg_name];
                // collect the input rows for this group
                let rows_in = list();
                let r = 0;
                while r < len(idxs) {
                    rows_in.push(self.irow(idxs[r]));
                    r += 1;
                }
                out_cols[agg_name].push(fn_1(rows_in));
                a2 += 1;
            }
            g += 1;
        }
        let index = list();
        let i2 = 0;
        while i2 < len(sorted_keys) {
            index.push(i2);
            i2 += 1;
        }
        return new DataFrame(out_names, out_cols, index);
    }

    /// Value counts of a column as a frame (value, count).
    public fn value_counts(self, col_name: string) {
        let s = self.col(col_name);
        let res = s.value_counts();
        if res.is_err() {
            return res;
        }
        let vc = res.unwrap();
        return dataframe(map(
            "value", vc["values"],
            "count", vc["counts"]
        ));
    }

    /// Distinct values of a column (first-seen order).
    public fn unique(self, col_name: string) -> list {
        return self.col(col_name).unique();
    }

    /// Hash join with another frame on a shared key column.
    /// how: "inner" (default) | "left" | "outer".
    public fn join(self, other, on: string, how: string = "inner") {
        if not self.cols.has(on) {
            throw "join: left frame has no column '" + on + "'";
        }
        if not other.cols.has(on) {
            throw "join: right frame has no column '" + on + "'";
        }
        let mode = how;
        if mode == "" {
            mode = "inner";
        }
        if mode != "inner" {
            if mode != "left" {
                if mode != "outer" {
                    throw "join: how must be inner/left/outer";
                }
            }
        }
        // right-side lookup: key -> list of row positions
        let lookup = map();
        let j = 0;
        while j < other.row_count() {
            let k = value_key(other.cols[on][j]);
            if lookup.has(k) {
                lookup[k].push(j);
            } else {
                lookup.set(k, list(j));
            }
            j += 1;
        }
        // right columns carried over (skip the shared key)
        let right_names = list();
        let r = 0;
        while r < len(other.col_names) {
            let name = other.col_names[r];
            if name != on {
                right_names.push(name);
            }
            r += 1;
        }
        let out_names = list();
        let lc = 0;
        while lc < len(self.col_names) {
            out_names.push(self.col_names[lc]);
            lc += 1;
        }
        let rc = 0;
        while rc < len(right_names) {
            out_names.push(right_names[rc]);
            rc += 1;
        }
        let out_cols = map();
        let c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let index = list();
        let seen_right = map();
        // walk left rows
        let i = 0;
        while i < self.row_count() {
            let k = value_key(self.cols[on][i]);
            let matched = false;
            if lookup.has(k) {
                let mates = lookup[k];
                let m = 0;
                while m < len(mates) {
                    let src = mates[m];
                    append_joined(self, other, i, src, right_names, out_cols);
                    index.push(len(index));
                    seen_right.set(k, true);
                    matched = true;
                    m += 1;
                }
            }
            if not matched {
                if mode != "inner" {
                    // left row with null-filled right columns
                    let lc2 = 0;
                    while lc2 < len(self.col_names) {
                        out_cols[self.col_names[lc2]].push(self.cols[self.col_names[lc2]][i]);
                        lc2 += 1;
                    }
                    let rc2 = 0;
                    while rc2 < len(right_names) {
                        out_cols[right_names[rc2]].push(null);
                        rc2 += 1;
                    }
                    index.push(len(index));
                }
            }
            i += 1;
        }
        if mode == "outer" {
            // right rows with no left match
            let j2 = 0;
            while j2 < other.row_count() {
                let k2 = value_key(other.cols[on][j2]);
                if not seen_right.has(k2) {
                    let lc3 = 0;
                    while lc3 < len(self.col_names) {
                        if self.col_names[lc3] == on {
                            out_cols[on].push(other.cols[on][j2]);
                        } else {
                            out_cols[self.col_names[lc3]].push(null);
                        }
                        lc3 += 1;
                    }
                    let rc3 = 0;
                    while rc3 < len(right_names) {
                        out_cols[right_names[rc3]].push(other.cols[right_names[rc3]][j2]);
                        rc3 += 1;
                    }
                    index.push(len(index));
                }
                j2 += 1;
            }
        }
        let out_index = list();
        let z = 0;
        while z < len(index) {
            out_index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out_cols, out_index);
    }

    /// Append another frame's rows (same columns required).
    public fn concat_rows(self, other) {
        let c = 0;
        while c < len(other.col_names) {
            if not self.cols.has(other.col_names[c]) {
                throw "concat_rows: right frame column '" + other.col_names[c] + "' missing on the left";
            }
            c += 1;
        }
        let c2 = 0;
        while c2 < len(self.col_names) {
            if not other.cols.has(self.col_names[c2]) {
                throw "concat_rows: left frame column '" + self.col_names[c2] + "' missing on the right";
            }
            c2 += 1;
        }
        let names = core.copy_list(self.col_names);
        let cols = map();
        c = 0;
        while c < len(names) {
            let merged = core.copy_list(self.cols[names[c]]);
            let extra = other.cols[names[c]];
            let i = 0;
            while i < len(extra) {
                merged.push(extra[i]);
                i += 1;
            }
            cols.set(names[c], merged);
            c += 1;
        }
        let index = list();
        let total = self.row_count() + other.row_count();
        let i2 = 0;
        while i2 < total {
            index.push(i2);
            i2 += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// Summary statistics of numeric columns.
    ///
    /// One ROW per statistic, one COLUMN per numeric column, plus a leading
    /// "statistic" label column so the output is self-describing (the old
    /// layout had eight anonymous rows). Missing values are skipped.
    public fn describe(self) {
        let names = list("statistic");
        let data_cols = map();
        data_cols.set("statistic", list("count", "mean", "std", "min", "25%", "50%", "75%", "max"));
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            let nums = numeric_values(self.col(name));
            if len(nums) > 0 {
                let arr = new NDArray(list(len(nums)), nums, "float");
                names.push(name);
                data_cols.set(name, list(
                    len(nums),
                    st.mean(arr, null),
                    st.std(arr, 1),
                    st.min(arr, null),
                    st.percentile(arr, 25.0),
                    st.percentile(arr, 50.0),
                    st.percentile(arr, 75.0),
                    st.max(arr, null)
                ));
            }
            c += 1;
        }
        let index = list();
        let i = 0;
        while i < 8 {
            index.push(i);
            i += 1;
        }
        return new DataFrame(names, data_cols, index);
    }

    /// Column dtype / missing-value summary as text.
    public fn info(self) -> string {
        let lines = list();
        lines.push("columns: " + string(self.col_count()) + "   rows: " + string(self.row_count()));
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            let vals = self.cols[name];
            let nulls = 0;
            let i = 0;
            while i < len(vals) {
                if vals[i] == null {
                    nulls += 1;
                } elif is_nan_checked(vals[i]) {
                    nulls += 1;
                }
                i += 1;
            }
            lines.push("  " + fmt.pad_r(name, 16) + " " + fmt.pad_r(infer_col_dtype(vals), 8) + " non-null " + string(len(vals) - nulls) + "/" + string(len(vals)));
            c += 1;
        }
        return lines.join("\n");
    }

    /// Shift a column by `periods` rows (positive = downwards), null-filled.
    public fn shift(self, col_name: string, periods: int = 1) {
        if not self.cols.has(col_name) {
            throw "shift: no column named '" + col_name + "'";
        }
        let n = self.row_count();
        let vals = list();
        let i = 0;
        while i < n {
            let src = i - periods;
            if src < 0 {
                vals.push(null);
            } elif src >= n {
                vals.push(null);
            } else {
                vals.push(self.cols[col_name][src]);
            }
            i += 1;
        }
        return new Series(col_name, vals, null);
    }

    /// Period-over-period fractional change of a column.
    public fn pct_change(self, col_name: string, periods: int = 1) {
        if not self.cols.has(col_name) {
            throw "pct_change: no column named '" + col_name + "'";
        }
        let prev = self.shift(col_name, periods).values;
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            let cur = self.cols[col_name][i];
            let old = prev[i];
            if cur == null {
                vals.push(null);
            } elif old == null {
                vals.push(null);
            } else {
                let c = fmt.to_float_or(cur, nan());
                let o = fmt.to_float_or(old, nan());
                if is_nan(c) {
                    vals.push(null);
                } elif is_nan(o) {
                    vals.push(null);
                } elif o == 0.0 {
                    vals.push(null);
                } else {
                    vals.push(c / o - 1.0);
                }
            }
            i += 1;
        }
        return new Series(col_name, vals, "float");
    }

    /// Period-over-period difference of a column (x_t - x_{t-periods}).
    public fn diff_col(self, col_name: string, periods: int = 1) {
        if not self.cols.has(col_name) {
            throw "diff_col: no column named '" + col_name + "'";
        }
        let prev = self.shift(col_name, periods).values;
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            let cur = self.cols[col_name][i];
            let old = prev[i];
            if cur == null {
                vals.push(null);
            } elif old == null {
                vals.push(null);
            } else {
                let c = fmt.to_float_or(cur, nan());
                let o = fmt.to_float_or(old, nan());
                if is_nan(c) {
                    vals.push(null);
                } elif is_nan(o) {
                    vals.push(null);
                } else {
                    vals.push(c - o);
                }
            }
            i += 1;
        }
        return new Series(col_name, vals, "float");
    }

    /// Sort by several columns at once (stable; ties keep row order).
    public fn sort_by(self, keys: list, descending: bool = false) {
        if len(keys) == 0 {
            throw "sort_by: at least one key column is required";
        }
        let k = 0;
        while k < len(keys) {
            if not self.cols.has(string(keys[k])) {
                throw "sort_by: no column named '" + string(keys[k]) + "'";
            }
            k += 1;
        }
        let positions = list();
        let i = 0;
        while i < self.row_count() {
            positions.push(i);
            i += 1;
        }
        let desc = descending;
        let sorted = positions.sorted_by(fn(a, b) {
            let kk = 0;
            while kk < len(keys) {
                let name = string(keys[kk]);
                let r = cmp_any_raw(self.cols[name][a], self.cols[name][b]);
                if r != 0 {
                    if desc {
                        return -r;
                    }
                    return r;
                }
                kk += 1;
            }
            if a < b {
                return -1;
            }
            if a > b {
                return 1;
            }
            return 0;
        });
        return self.take_rows(sorted);
    }

    /// Group by one or more key columns and aggregate.
    /// `aggs` maps output name -> fn(rows). Key columns keep their values.
    public fn groupby_multi(self, keys: list, aggs: map) {
        if len(keys) == 0 {
            throw "groupby_multi: at least one key column is required";
        }
        let k = 0;
        while k < len(keys) {
            if not self.cols.has(string(keys[k])) {
                throw "groupby_multi: no column named '" + string(keys[k]) + "'";
            }
            k += 1;
        }
        let groups = map();
        let key_order = list();
        let i = 0;
        while i < self.row_count() {
            let kk = join_keys(self, keys, i);
            if groups.has(kk) {
                groups[kk].push(i);
            } else {
                groups.set(kk, list(i));
                key_order.push(kk);
            }
            i += 1;
        }
        let sorted_keys = key_order.sorted_by(fn(a, b) {
            if a < b {
                return -1;
            }
            if a > b {
                return 1;
            }
            return 0;
        });
        let out_names = list();
        k = 0;
        while k < len(keys) {
            out_names.push(string(keys[k]));
            k += 1;
        }
        let agg_names = aggs.keys();
        let a = 0;
        while a < len(agg_names) {
            out_names.push(string(agg_names[a]));
            a += 1;
        }
        let out_cols = map();
        let c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let g = 0;
        while g < len(sorted_keys) {
            let kk2 = sorted_keys[g];
            let idxs = groups[kk2];
            let first = idxs[0];
            k = 0;
            while k < len(keys) {
                let name = string(keys[k]);
                out_cols[name].push(self.cols[name][first]);
                k += 1;
            }
            let a2 = 0;
            while a2 < len(agg_names) {
                let agg_name = string(agg_names[a2]);
                let fn_1 = aggs[agg_name];
                let rows_in = list();
                let r = 0;
                while r < len(idxs) {
                    rows_in.push(self.irow(idxs[r]));
                    r += 1;
                }
                out_cols[agg_name].push(fn_1(rows_in));
                a2 += 1;
            }
            g += 1;
        }
        let index = list();
        let z = 0;
        while z < len(sorted_keys) {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out_cols, index);
    }

    /// Bin a numeric column into `bins` equal-width buckets (0-based ids).
    public fn cut(self, col_name: string, bins: int) {
        if not self.cols.has(col_name) {
            throw "cut: no column named '" + col_name + "'";
        }
        if bins <= 0 {
            throw "cut: bins must be positive";
        }
        let nums = numeric_values(self.col(col_name));
        if len(nums) == 0 {
            return err("cut: column has no numeric values");
        }
        let arr = new NDArray(list(len(nums)), nums, "float");
        let lo = st.min(arr, null);
        let hi = st.max(arr, null);
        let width = (hi - lo) / float(bins);
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            let v = fmt.to_float_or(self.cols[col_name][i], nan());
            if is_nan(v) {
                vals.push(null);
            } elif width == 0.0 {
                vals.push(0);
            } else {
                let b = int((v - lo) / width);
                if b < 0 {
                    b = 0;
                }
                if b >= bins {
                    b = bins - 1;
                }
                vals.push(b);
            }
            i += 1;
        }
        return new Series(col_name, vals, "int");
    }

    /// Quantile binning into `q` equal-frequency buckets (0-based ids).
    public fn qcut(self, col_name: string, q: int) {
        if not self.cols.has(col_name) {
            throw "qcut: no column named '" + col_name + "'";
        }
        if q <= 0 {
            throw "qcut: q must be positive";
        }
        let nums = numeric_values(self.col(col_name));
        if len(nums) == 0 {
            return err("qcut: column has no numeric values");
        }
        let arr = new NDArray(list(len(nums)), nums, "float");
        let edges = list();
        let i = 0;
        while i < q {
            edges.push(st.percentile(arr, 100.0 * float(i) / float(q)));
            i += 1;
        }
        let vals = list();
        i = 0;
        while i < self.row_count() {
            let v = fmt.to_float_or(self.cols[col_name][i], nan());
            if is_nan(v) {
                vals.push(null);
            } else {
                let b = 0;
                let e = 1;
                while e < q {
                    if v >= edges[e] {
                        b = e;
                    }
                    e += 1;
                }
                vals.push(b);
            }
            i += 1;
        }
        return new Series(col_name, vals, "int");
    }

    /// Random row sample (without replacement unless `replace` is true).
    public fn sample(self, n: int, seed: int = 0, replace: bool = false) {
        let rows = self.row_count();
        if n <= 0 {
            throw "sample: n must be positive";
        }
        if replace {
            if rows == 0 {
                return err("sample: cannot sample from an empty frame");
            }
        } else {
            if n > rows {
                return err("sample: cannot draw " + string(n) + " rows from " + string(rows) + " without replacement");
            }
        }
        let saved = rnd.get_state();
        rnd.set_seed(seed);
        let picks = list();
        if replace {
            let i = 0;
            while i < n {
                picks.push(rnd.randint(0, rows - 1));
                i += 1;
            }
        } else {
            let perm = rnd.permutation(rows);
            let i = 0;
            while i < n {
                picks.push(perm.data[i]);
                i += 1;
            }
        }
        rnd.set_state(saved);
        return ok(self.take_rows(picks));
    }

    /// Merge with another frame.
    ///
    ///   on        shared key column(s); or use left_on / right_on
    ///   how       "inner" | "left" | "outer"
    ///   suffixes  (left, right) applied to colliding names, default ("", "_right")
    ///   indicator add a "_merge" column: both | left_only | right_only
    public fn merge(self, other, on = null, how: string = "inner", left_on = null, right_on = null, suffixes = null, indicator: bool = false) {
        let lkeys = list();
        let rkeys = list();
        if left_on != null {
            lkeys = key_list(left_on);
            if right_on == null {
                rkeys = core.copy_list(lkeys);
            } else {
                rkeys = key_list(right_on);
            }
        } else {
            if on == null {
                throw "merge: pass on, or left_on and right_on";
            }
            lkeys = key_list(on);
            rkeys = core.copy_list(lkeys);
        }
        if len(lkeys) != len(rkeys) {
            return err("merge: " + string(len(lkeys)) + " left keys but " + string(len(rkeys)) + " right keys");
        }
        let k = 0;
        while k < len(lkeys) {
            if not self.cols.has(lkeys[k]) {
                return err("merge: left frame has no column '" + lkeys[k] + "'");
            }
            if not other.cols.has(rkeys[k]) {
                return err("merge: right frame has no column '" + rkeys[k] + "'");
            }
            k += 1;
        }
        let mode = how;
        if mode == "" {
            mode = "inner";
        }
        if mode != "inner" {
            if mode != "left" {
                if mode != "outer" {
                    return err("merge: how must be inner/left/outer");
                }
            }
        }
        let suf_l = "";
        let suf_r = "_right";
        if suffixes != null {
            if len(suffixes) != 2 {
                return err("merge: suffixes must be a pair");
            }
            suf_l = string(suffixes[0]);
            suf_r = string(suffixes[1]);
        }
        // keys shared by name are emitted once, from the left
        let shared = list();
        k = 0;
        while k < len(lkeys) {
            let c = 0;
            while c < len(rkeys) {
                if lkeys[k] == rkeys[c] {
                    shared.push(lkeys[k]);
                }
                c += 1;
            }
            k += 1;
        }
        // right-side payload: everything not a right key, plus right keys whose
        // names differ from the left key
        let right_src = list();
        let r = 0;
        while r < len(other.col_names) {
            let name = other.col_names[r];
            let is_rkey = false;
            k = 0;
            while k < len(rkeys) {
                if rkeys[k] == name {
                    is_rkey = true;
                }
                k += 1;
            }
            if not is_rkey {
                right_src.push(name);
            }
            r += 1;
        }
        k = 0;
        while k < len(rkeys) {
            let in_shared = false;
            let c = 0;
            while c < len(shared) {
                if shared[c] == rkeys[k] {
                    in_shared = true;
                }
                c += 1;
            }
            if not in_shared {
                right_src.push(rkeys[k]);
            }
            k += 1;
        }
        let right_names = list();
        r = 0;
        while r < len(right_src) {
            let name = right_src[r];
            if self.cols.has(name) {
                right_names.push(name + suf_r);
            } else {
                right_names.push(name);
            }
            r += 1;
        }
        let out_names = list();
        let c2 = 0;
        while c2 < len(self.col_names) {
            let name = self.col_names[c2];
            let collides = false;
            r = 0;
            while r < len(right_src) {
                if right_src[r] == name {
                    collides = true;
                }
                r += 1;
            }
            if collides {
                if suf_l != "" {
                    out_names.push(name + suf_l);
                } else {
                    out_names.push(name);
                }
            } else {
                out_names.push(name);
            }
            c2 += 1;
        }
        r = 0;
        while r < len(right_names) {
            out_names.push(right_names[r]);
            r += 1;
        }
        if indicator {
            out_names.push("_merge");
        }
        let out = map();
        c2 = 0;
        while c2 < len(out_names) {
            out.set(out_names[c2], list());
            c2 += 1;
        }
        let lookup = map();
        let j = 0;
        while j < other.row_count() {
            let kk = join_keys(other, rkeys, j);
            if lookup.has(kk) {
                lookup[kk].push(j);
            } else {
                lookup.set(kk, list(j));
            }
            j += 1;
        }
        let seen = map();
        let i = 0;
        while i < self.row_count() {
            let kk = join_keys(self, lkeys, i);
            let matched = false;
            if lookup.has(kk) {
                let mates = lookup[kk];
                let m = 0;
                while m < len(mates) {
                    let src = mates[m];
                    let lc = 0;
                    while lc < len(self.col_names) {
                        out[out_names[lc]].push(self.cols[self.col_names[lc]][i]);
                        lc += 1;
                    }
                    let rc = 0;
                    while rc < len(right_names) {
                        out[right_names[rc]].push(other.cols[right_src[rc]][src]);
                        rc += 1;
                    }
                    if indicator {
                        out["_merge"].push("both");
                    }
                    matched = true;
                    m += 1;
                }
                seen.set(kk, true);
            }
            if not matched {
                if mode != "inner" {
                    let lc2 = 0;
                    while lc2 < len(self.col_names) {
                        out[out_names[lc2]].push(self.cols[self.col_names[lc2]][i]);
                        lc2 += 1;
                    }
                    let rc2 = 0;
                    while rc2 < len(right_names) {
                        out[right_names[rc2]].push(null);
                        rc2 += 1;
                    }
                    if indicator {
                        out["_merge"].push("left_only");
                    }
                }
            }
            i += 1;
        }
        if mode == "outer" {
            let j2 = 0;
            while j2 < other.row_count() {
                let kk2 = join_keys(other, rkeys, j2);
                if not seen.has(kk2) {
                    let lc3 = 0;
                    while lc3 < len(self.col_names) {
                        let name = self.col_names[lc3];
                        let is_shared = false;
                        k = 0;
                        while k < len(shared) {
                            if shared[k] == name {
                                is_shared = true;
                            }
                            k += 1;
                        }
                        if is_shared {
                            out[out_names[lc3]].push(other.cols[name][j2]);
                        } else {
                            out[out_names[lc3]].push(null);
                        }
                        lc3 += 1;
                    }
                    let rc3 = 0;
                    while rc3 < len(right_names) {
                        out[right_names[rc3]].push(other.cols[right_src[rc3]][j2]);
                        rc3 += 1;
                    }
                    if indicator {
                        out["_merge"].push("right_only");
                    }
                }
                j2 += 1;
            }
        }
        let index = list();
        let z = 0;
        while z < len(out[out_names[0]]) {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out, index);
    }

    /// Pivot long data into a matrix: one row per `index_col` value, one column
    /// per `columns_col` value, cells aggregated from `values_col`.
    /// agg: "mean" (default) | "sum" | "count" | "min" | "max" | "median".
    public fn pivot_table(self, index_col: string, columns_col: string, values_col: string, agg: string = "mean") {
        if not self.cols.has(index_col) {
            throw "pivot_table: no column named '" + index_col + "'";
        }
        if not self.cols.has(columns_col) {
            throw "pivot_table: no column named '" + columns_col + "'";
        }
        if not self.cols.has(values_col) {
            throw "pivot_table: no column named '" + values_col + "'";
        }
        let row_vals = unique_values(self.cols[index_col]);
        let col_vals = unique_values(self.cols[columns_col]);
        // bucket values by (row, col) key
        let buckets = map();
        let i = 0;
        while i < self.row_count() {
            let rk = value_key(self.cols[index_col][i]);
            let ck = value_key(self.cols[columns_col][i]);
            let bk = rk + "\u{1}" + ck;
            if buckets.has(bk) {
                buckets[bk].push(self.cols[values_col][i]);
            } else {
                buckets.set(bk, list(self.cols[values_col][i]));
            }
            i += 1;
        }
        let out_names = list(index_col);
        let c = 0;
        while c < len(col_vals) {
            out_names.push(string(col_vals[c]));
            c += 1;
        }
        let out_cols = map();
        c = 0;
        while c < len(out_names) {
            out_cols.set(out_names[c], list());
            c += 1;
        }
        let r = 0;
        while r < len(row_vals) {
            out_cols[index_col].push(row_vals[r]);
            let rk2 = value_key(row_vals[r]);
            let c2 = 0;
            while c2 < len(col_vals) {
                let bk2 = rk2 + "\u{1}" + value_key(col_vals[c2]);
                if buckets.has(bk2) {
                    out_cols[string(col_vals[c2])].push(aggregate_values(buckets[bk2], agg));
                } else {
                    out_cols[string(col_vals[c2])].push(null);
                }
                c2 += 1;
            }
            r += 1;
        }
        let index = list();
        let z = 0;
        while z < len(row_vals) {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out_cols, index);
    }

    /// Wide -> long. `id_vars` stay as identifier columns; every column in
    /// `value_vars` (default: all the others) contributes one row per original
    /// row, with its name in `var_name` and its value in `value_name`.
    public fn melt(self, id_vars = null, value_vars = null, var_name: string = "variable", value_name: string = "value") {
        let ids = list();
        if id_vars != null {
            let i = 0;
            while i < len(id_vars) {
                let name = string(id_vars[i]);
                if not self.cols.has(name) {
                    throw "melt: no column named '" + name + "'";
                }
                ids.push(name);
                i += 1;
            }
        }
        let vals = list();
        if value_vars == null {
            let c = 0;
            while c < len(self.col_names) {
                let name = self.col_names[c];
                let is_id = false;
                let k = 0;
                while k < len(ids) {
                    if ids[k] == name {
                        is_id = true;
                    }
                    k += 1;
                }
                if not is_id {
                    vals.push(name);
                }
                c += 1;
            }
        } else {
            let i = 0;
            while i < len(value_vars) {
                let name = string(value_vars[i]);
                if not self.cols.has(name) {
                    throw "melt: no column named '" + name + "'";
                }
                vals.push(name);
                i += 1;
            }
        }
        if len(vals) == 0 {
            throw "melt: no value columns left";
        }
        let out_names = core.copy_list(ids);
        out_names.push(var_name);
        out_names.push(value_name);
        let out = map();
        let c2 = 0;
        while c2 < len(out_names) {
            out.set(out_names[c2], list());
            c2 += 1;
        }
        let i2 = 0;
        while i2 < self.row_count() {
            let k2 = 0;
            while k2 < len(vals) {
                let j = 0;
                while j < len(ids) {
                    out[ids[j]].push(self.cols[ids[j]][i2]);
                    j += 1;
                }
                out[var_name].push(vals[k2]);
                out[value_name].push(self.cols[vals[k2]][i2]);
                k2 += 1;
            }
            i2 += 1;
        }
        let total = self.row_count() * len(vals);
        let index = list();
        let z = 0;
        while z < total {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out, index);
    }

    /// Wide -> long with the row labels kept: one (index, variable, value)
    /// triple per cell. The inverse of `unstack`.
    public fn stack(self, var_name: string = "variable", value_name: string = "value") {
        if self.cols.has("index") {
            throw "stack: the frame already has a column called 'index'";
        }
        let idx = list();
        let vars = list();
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            let c = 0;
            while c < len(self.col_names) {
                let name = self.col_names[c];
                idx.push(self.index[i]);
                vars.push(name);
                vals.push(self.cols[name][i]);
                c += 1;
            }
            i += 1;
        }
        let total = self.row_count() * self.col_count();
        let index = list();
        let z = 0;
        while z < total {
            index.push(z);
            z += 1;
        }
        return new DataFrame(
            list("index", var_name, value_name),
            map("index", idx, var_name, vars, value_name, vals),
            index
        );
    }

    /// Long -> wide without aggregation. One row per distinct `index_col`
    /// value, one column per distinct `columns_col` value. Duplicate cells are
    /// an error — use pivot_table when you want an aggregate.
    public fn unstack(self, index_col: string, columns_col: string, values_col: string) {
        if not self.cols.has(index_col) {
            return err("unstack: no column named '" + index_col + "'");
        }
        if not self.cols.has(columns_col) {
            return err("unstack: no column named '" + columns_col + "'");
        }
        if not self.cols.has(values_col) {
            return err("unstack: no column named '" + values_col + "'");
        }
        let row_vals = seen_values(self.cols[index_col]);
        let col_vals = seen_values(self.cols[columns_col]);
        let cells = map();
        let i = 0;
        while i < self.row_count() {
            let rk = value_key(self.cols[index_col][i]);
            let ck = value_key(self.cols[columns_col][i]);
            let key = rk + "\u{1}" + ck;
            if cells.has(key) {
                return err("unstack: duplicate cell for " + string(self.cols[index_col][i]) + " / " + string(self.cols[columns_col][i]));
            }
            cells.set(key, self.cols[values_col][i]);
            i += 1;
        }
        let out_names = list(index_col);
        let c = 0;
        while c < len(col_vals) {
            out_names.push(string(col_vals[c]));
            c += 1;
        }
        let out = map();
        c = 0;
        while c < len(out_names) {
            out.set(out_names[c], list());
            c += 1;
        }
        let r = 0;
        while r < len(row_vals) {
            out[index_col].push(row_vals[r]);
            let rk2 = value_key(row_vals[r]);
            let c2 = 0;
            while c2 < len(col_vals) {
                let key2 = rk2 + "\u{1}" + value_key(col_vals[c2]);
                if cells.has(key2) {
                    out[string(col_vals[c2])].push(cells[key2]);
                } else {
                    out[string(col_vals[c2])].push(null);
                }
                c2 += 1;
            }
            r += 1;
        }
        let index = list();
        let z = 0;
        while z < len(row_vals) {
            index.push(z);
            z += 1;
        }
        return ok(new DataFrame(out_names, out, index));
    }

    /// Group by `key` and apply built-in aggregates.
    /// `spec` maps a column to an agg name or a list of them:
    ///   map("revenue", list("mean", "sum"))  ->  revenue_mean, revenue_sum
    /// Built-ins: mean sum count min max std median first last.
    public fn groupby_agg(self, key, spec: map) {
        let keys = key_list(key);
        let k = 0;
        while k < len(keys) {
            if not self.cols.has(keys[k]) {
                return err("groupby_agg: no column named '" + keys[k] + "'");
            }
            k += 1;
        }
        let spec_cols = spec.keys();
        let c = 0;
        while c < len(spec_cols) {
            if not self.cols.has(string(spec_cols[c])) {
                return err("groupby_agg: no column named '" + string(spec_cols[c]) + "'");
            }
            c += 1;
        }
        // bucket row indices by composite key
        let groups = map();
        let order = list();
        let i = 0;
        while i < self.row_count() {
            let kk = join_keys(self, keys, i);
            if groups.has(kk) {
                groups[kk].push(i);
            } else {
                groups.set(kk, list(i));
                order.push(kk);
            }
            i += 1;
        }
        let sorted_keys = order.sorted_by(fn(a, b) {
            if a < b {
                return -1;
            }
            if a > b {
                return 1;
            }
            return 0;
        });
        let out_names = core.copy_list(keys);
        let plan = list();
        c = 0;
        while c < len(spec_cols) {
            let col = string(spec_cols[c]);
            let agg = spec[col];
            let names = list();
            if type_of(agg) == "list" {
                let q = 0;
                while q < len(agg) {
                    names.push(string(agg[q]));
                    q += 1;
                }
            } else {
                names.push(string(agg));
            }
            let q = 0;
            while q < len(names) {
                out_names.push(col + "_" + names[q]);
                plan.push(list(col, names[q]));
                q += 1;
            }
            c += 1;
        }
        let out = map();
        c = 0;
        while c < len(out_names) {
            out.set(out_names[c], list());
            c += 1;
        }
        let g = 0;
        while g < len(sorted_keys) {
            let idxs = groups[sorted_keys[g]];
            k = 0;
            while k < len(keys) {
                out[keys[k]].push(self.cols[keys[k]][idxs[0]]);
                k += 1;
            }
            let q = 0;
            while q < len(plan) {
                let col = plan[q][0];
                let agg = plan[q][1];
                let vals = list();
                let r = 0;
                while r < len(idxs) {
                    let v = self.cols[col][idxs[r]];
                    if v != null {
                        vals.push(v);
                    }
                    r += 1;
                }
                out[out_names[len(keys) + q]].push(agg_values(vals, agg));
                q += 1;
            }
            g += 1;
        }
        let index = list();
        let z = 0;
        while z < len(sorted_keys) {
            index.push(z);
            z += 1;
        }
        return ok(new DataFrame(out_names, out, index));
    }

    /// Group-wise transform: every row receives its own group's aggregate,
    /// so the result lines up with the frame (pandas groupby().transform()).
    public fn transform(self, key, col_name: string, agg: string = "mean") {
        let keys = key_list(key);
        if not self.cols.has(col_name) {
            throw "transform: no column named " + col_name;
        }
        let sums = map();
        let counts = map();
        let values = map();
        let i = 0;
        while i < self.row_count() {
            let kk = join_keys(self, keys, i);
            let v = self.cols[col_name][i];
            if v != null {
                if not values.has(kk) {
                    values.set(kk, list());
                }
                values[kk].push(v);
            }
            i += 1;
        }
        let cache = map();
        let out = list();
        i = 0;
        while i < self.row_count() {
            let kk = join_keys(self, keys, i);
            if not cache.has(kk) {
                let vals = list();
                if values.has(kk) {
                    vals = values[kk];
                }
                cache.set(kk, agg_values(vals, agg));
            }
            out.push(cache[kk]);
            i += 1;
        }
        return new Series(col_name, out, "float");
    }

    /// Keep the first occurrence of each distinct row (optionally only over
    /// the given columns).
    public fn drop_duplicates(self, subset) {
        let names = list();
        if subset == null {
            names = core.copy_list(self.col_names);
        } else {
            let i = 0;
            while i < len(subset) {
                let name = string(subset[i]);
                if not self.cols.has(name) {
                    throw "drop_duplicates: no column named '" + name + "'";
                }
                names.push(name);
                i += 1;
            }
        }
        let seen = map();
        let keep = list();
        let r = 0;
        while r < self.row_count() {
            let k = join_keys(self, names, r);
            if not seen.has(k) {
                seen.set(k, true);
                keep.push(r);
            }
            r += 1;
        }
        return self.take_rows(keep);
    }

    /// Rows of the n largest values in `col_name` (stable).
    public fn nlargest(self, col_name: string, n: int) {
        return self.sort_values(col_name, true).head(n);
    }

    /// Rows of the n smallest values in `col_name` (stable).
    public fn nsmallest(self, col_name: string, n: int) {
        return self.sort_values(col_name, false).head(n);
    }

    /// Rolling aggregate of one column, aligned to the frame's rows.
    public fn rolling(self, col_name: string, window: int, agg: string = "mean", min_periods = null, center: bool = false) {
        return self.col(col_name).rolling(window, agg, min_periods, center);
    }

    /// Expanding aggregate of one column.
    public fn expanding(self, col_name: string, agg: string = "mean", min_periods: int = 1) {
        return self.col(col_name).expanding(agg, min_periods);
    }

    /// Exponentially weighted mean of one column.
    public fn ewm(self, col_name: string, span: int, min_periods: int = 1) {
        return self.col(col_name).ewm(span, min_periods);
    }

    /// Apply a function to every value of one column -> new Series.
    public fn apply_col(self, col_name: string, fn_1) {
        if not self.cols.has(col_name) {
            throw "apply_col: no column named '" + col_name + "'";
        }
        let vals = list();
        let i = 0;
        while i < self.row_count() {
            vals.push(fn_1(self.cols[col_name][i]));
            i += 1;
        }
        return new Series(col_name, vals, null);
    }

    /// Pearson correlation matrix over the numeric columns.
    public fn corr(self) {
        let names = list();
        let series = list();
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            let nums = numeric_values(self.col(name));
            if len(nums) > 0 {
                if len(nums) == self.row_count() {
                    names.push(name);
                    series.push(nums);
                }
            }
            c += 1;
        }
        let k = len(names);
        let cols = map();
        let a = 0;
        while a < k {
            let row = list();
            let b = 0;
            while b < k {
                if a == b {
                    row.push(1.0);
                } else {
                    let xa = new NDArray(list(len(series[a])), core.copy_list(series[a]), "float");
                    let xb = new NDArray(list(len(series[b])), core.copy_list(series[b]), "float");
                    row.push(st.corrcoef(xa, xb).at(list(0, 1)));
                }
                b += 1;
            }
            cols.set(names[a], row);
            a += 1;
        }
        let index = list();
        let z = 0;
        while z < k {
            index.push(z);
            z += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// GitHub-flavoured Markdown table of the whole frame.
    public fn to_markdown(self, precision: int = 4) -> string {
        let lines = list();
        let head = list();
        let c = 0;
        while c < len(self.col_names) {
            head.push(self.col_names[c]);
            c += 1;
        }
        lines.push("| " + head.join(" | ") + " |");
        let sep = list();
        c = 0;
        while c < len(head) {
            sep.push("---");
            c += 1;
        }
        lines.push("| " + sep.join(" | ") + " |");
        let i = 0;
        while i < self.row_count() {
            let cells = list();
            let c2 = 0;
            while c2 < len(self.col_names) {
                cells.push(df_val(self.cols[self.col_names[c2]][i], precision, ""));
                c2 += 1;
            }
            lines.push("| " + cells.join(" | ") + " |");
            i += 1;
        }
        return lines.join("\n");
    }

    /// Boolean mask: True where the row duplicates an earlier row.
    public fn duplicated(self, subset = null) {
        let names = list();
        if subset == null {
            names = core.copy_list(self.col_names);
        } else {
            let i = 0;
            while i < len(subset) {
                names.push(string(subset[i]));
                i += 1;
            }
        }
        let seen = map();
        let out = list();
        let r = 0;
        while r < self.row_count() {
            let k = join_keys(self, names, r);
            if seen.has(k) {
                out.push(true);
            } else {
                seen.set(k, true);
                out.push(false);
            }
            r += 1;
        }
        return new Series("duplicated", out, "bool");
    }

    /// Boolean mask: lo <= value <= hi (inclusive) on one column.
    public fn between(self, col_name: string, lo, hi, inclusive: bool = true) {
        if not self.cols.has(col_name) {
            throw "between: no column named " + col_name;
        }
        let out = list();
        let i = 0;
        while i < self.row_count() {
            let v = self.cols[col_name][i];
            if v == null {
                out.push(false);
            } else {
                let f = core.to_float_safe(v);
                let inside = false;
                if inclusive {
                    if f >= core.to_float_safe(lo) {
                        if f <= core.to_float_safe(hi) {
                            inside = true;
                        }
                    }
                } else {
                    if f > core.to_float_safe(lo) {
                        if f < core.to_float_safe(hi) {
                            inside = true;
                        }
                    }
                }
                out.push(inside);
            }
            i += 1;
        }
        return new Series(col_name, out, "bool");
    }

    /// Encode a column as integer codes in first-seen order.
    /// Returns ok(map("codes", int Series, "uniques", list)).
    public fn factorize(self, col_name: string) {
        if not self.cols.has(col_name) {
            return err("factorize: no column named '" + col_name + "'");
        }
        let index_of = map();
        let uniques = list();
        let codes = list();
        let i = 0;
        while i < self.row_count() {
            let v = self.cols[col_name][i];
            let k = value_key(v);
            if index_of.has(k) {
                codes.push(index_of[k]);
            } else {
                let id = len(uniques);
                index_of.set(k, id);
                uniques.push(v);
                codes.push(id);
            }
            i += 1;
        }
        return ok(map(
            "codes", new Series(col_name, codes, "int"),
            "uniques", uniques
        ));
    }

    /// One-hot encode the given columns; other columns are carried over.
    /// Dummy columns are named "col=value".
    public fn get_dummies(self, cols = null, prefix_sep: string = "=") {
        let targets = list();
        if cols == null {
            targets = core.copy_list(self.col_names);
        } else {
            let i = 0;
            while i < len(cols) {
                let name = string(cols[i]);
                if not self.cols.has(name) {
                    throw "get_dummies: no column named '" + name + "'";
                }
                targets.push(name);
                i += 1;
            }
        }
        let out_names = list();
        let out = map();
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            let is_target = false;
            let t = 0;
            while t < len(targets) {
                if targets[t] == name {
                    is_target = true;
                }
                t += 1;
            }
            if is_target {
                let levels = seen_values(self.cols[name]);
                let lv = 0;
                while lv < len(levels) {
                    let dname = name + prefix_sep + string(levels[lv]);
                    out_names.push(dname);
                    out.set(dname, list());
                    lv += 1;
                }
            } else {
                out_names.push(name);
                out.set(name, list());
            }
            c += 1;
        }
        let r = 0;
        while r < self.row_count() {
            c = 0;
            while c < len(self.col_names) {
                let name = self.col_names[c];
                let is_target = false;
                let t = 0;
                while t < len(targets) {
                    if targets[t] == name {
                        is_target = true;
                    }
                    t += 1;
                }
                if is_target {
                    let levels = seen_values(self.cols[name]);
                    let here = value_key(self.cols[name][r]);
                    let lv = 0;
                    while lv < len(levels) {
                        let dname = name + prefix_sep + string(levels[lv]);
                        if value_key(levels[lv]) == here {
                            out[dname].push(1);
                        } else {
                            out[dname].push(0);
                        }
                        lv += 1;
                    }
                } else {
                    out[name].push(self.cols[name][r]);
                }
                c += 1;
            }
            r += 1;
        }
        let index = list();
        let z = 0;
        while z < self.row_count() {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out, index);
    }

    /// Expand list-valued cells into one row per element (other columns repeat).
    public fn explode(self, col_name: string) {
        if not self.cols.has(col_name) {
            throw "explode: no column named '" + col_name + "'";
        }
        let out_names = core.copy_list(self.col_names);
        let out = map();
        let c = 0;
        while c < len(out_names) {
            out.set(out_names[c], list());
            c += 1;
        }
        let i = 0;
        while i < self.row_count() {
            let cell = self.cols[col_name][i];
            let items = list();
            if type_of(cell) == "list" {
                items = cell;
            } else {
                items = list(cell);
            }
            let k = 0;
            while k < len(items) {
                c = 0;
                while c < len(out_names) {
                    let name = out_names[c];
                    if name == col_name {
                        out[name].push(items[k]);
                    } else {
                        out[name].push(self.cols[name][i]);
                    }
                    c += 1;
                }
                k += 1;
            }
            i += 1;
        }
        let index = list();
        let z = 0;
        while z < len(out[out_names[0]]) {
            index.push(z);
            z += 1;
        }
        return new DataFrame(out_names, out, index);
    }

    /// Concatenate another frame column-wise, aligning on row labels.
    /// how: "outer" (union, default) or "inner" (intersection).
    public fn concat_cols(self, other, how: string = "outer") {
        let mode = how;
        if mode != "inner" {
            if mode != "outer" {
                return err("concat_cols: how must be inner or outer");
            }
        }
        let lpos = map();
        let i = 0;
        while i < self.row_count() {
            lpos.set(value_key(self.index[i]), i);
            i += 1;
        }
        let rpos = map();
        i = 0;
        while i < other.row_count() {
            rpos.set(value_key(other.index[i]), i);
            i += 1;
        }
        let order = list();
        let seen = map();
        i = 0;
        while i < self.row_count() {
            let k = value_key(self.index[i]);
            if not seen.has(k) {
                seen.set(k, true);
                if mode == "outer" {
                    order.push(list(self.index[i], k));
                } elif rpos.has(k) {
                    order.push(list(self.index[i], k));
                }
            }
            i += 1;
        }
        if mode == "outer" {
            i = 0;
            while i < other.row_count() {
                let k = value_key(other.index[i]);
                if not seen.has(k) {
                    seen.set(k, true);
                    order.push(list(other.index[i], k));
                }
                i += 1;
            }
        }
        let out_names = core.copy_list(self.col_names);
        let right_names = list();
        let c = 0;
        while c < len(other.col_names) {
            let name = other.col_names[c];
            if self.cols.has(name) {
                right_names.push(name + "_r");
            } else {
                right_names.push(name);
            }
            c += 1;
        }
        c = 0;
        while c < len(right_names) {
            out_names.push(right_names[c]);
            c += 1;
        }
        let out = map();
        c = 0;
        while c < len(out_names) {
            out.set(out_names[c], list());
            c += 1;
        }
        let r = 0;
        while r < len(order) {
            let k = order[r][1];
            c = 0;
            while c < len(self.col_names) {
                let name = self.col_names[c];
                if lpos.has(k) {
                    out[name].push(self.cols[name][lpos[k]]);
                } else {
                    out[name].push(null);
                }
                c += 1;
            }
            c = 0;
            while c < len(other.col_names) {
                let name = other.col_names[c];
                if rpos.has(k) {
                    out[right_names[c]].push(other.cols[name][rpos[k]]);
                } else {
                    out[right_names[c]].push(null);
                }
                c += 1;
            }
            r += 1;
        }
        let index = list();
        let z = 0;
        while z < len(order) {
            index.push(order[z][0]);
            z += 1;
        }
        return new DataFrame(out_names, out, index);
    }

    /// Use a column as the row index, dropping it from the data.
    public fn set_index(self, col_name: string) {
        if not self.cols.has(col_name) {
            throw "set_index: no column named " + col_name;
        }
        let names = list();
        let cols = map();
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            if name != col_name {
                names.push(name);
                cols.set(name, core.copy_list(self.cols[name]));
            }
            c += 1;
        }
        return new DataFrame(names, cols, core.copy_list(self.cols[col_name]));
    }

    /// Turn the row labels into an "index" column and reset to 0..n-1.
    public fn reset_index(self) {
        if self.cols.has("index") {
            throw "reset_index: the frame already has a column called index";
        }
        let names = list("index");
        let cols = map();
        cols.set("index", core.copy_list(self.index));
        let c = 0;
        while c < len(self.col_names) {
            let name = self.col_names[c];
            names.push(name);
            cols.set(name, core.copy_list(self.cols[name]));
            c += 1;
        }
        let index = list();
        let z = 0;
        while z < self.row_count() {
            index.push(z);
            z += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// Reorder (and extend) rows to the given labels; missing labels are
    /// null-filled, and labels not present are dropped.
    public fn reindex(self, labels: list) {
        let pos = map();
        let i = 0;
        while i < self.row_count() {
            pos.set(value_key(self.index[i]), i);
            i += 1;
        }
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            cols.set(names[c], list());
            c += 1;
        }
        let index = list();
        let r = 0;
        while r < len(labels) {
            let k = value_key(labels[r]);
            c = 0;
            while c < len(names) {
                let name = names[c];
                if pos.has(k) {
                    cols[name].push(self.cols[name][pos[k]]);
                } else {
                    cols[name].push(null);
                }
                c += 1;
            }
            index.push(labels[r]);
            r += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// Row positions in the given order (helper for subsetting).
    fn take_rows(self, positions: list) {
        let names = core.copy_list(self.col_names);
        let cols = map();
        let c = 0;
        while c < len(names) {
            cols.set(names[c], list());
            c += 1;
        }
        let index = list();
        let r = 0;
        while r < len(positions) {
            let src = positions[r];
            let c2 = 0;
            while c2 < len(names) {
                cols[names[c2]].push(self.cols[names[c2]][src]);
                c2 += 1;
            }
            index.push(self.index[src]);
            r += 1;
        }
        return new DataFrame(names, cols, index);
    }

    /// Aligned text rendering (capped at PRINT_MAX_DF_ROWS).
    public fn str(self, precision: int = 4) -> string {
        let m = self.row_count();
        let head = 0;
        let tail = 0;
        if m > PRINT_MAX_DF_ROWS {
            head = PRINT_MAX_DF_ROWS / 2;
            tail = PRINT_MAX_DF_ROWS - head;
        }
        let rows_out = list();
        let i = 0;
        while i < m {
            if m > PRINT_MAX_DF_ROWS {
                if i == head {
                    rows_out.push(list("...", "..."));
                    i = m - tail;
                    continue;
                }
            }
            let row = list();
            let c = 0;
            while c < len(self.col_names) {
                row.push(df_val(self.cols[self.col_names[c]][i], precision, "NA"));
                c += 1;
            }
            rows_out.push(row);
            i += 1;
        }
        let body = fmt.table_str(self.col_names, rows_out);
        return body + "\n\n[" + string(m) + " rows x " + string(self.col_count()) + " columns]";
    }

    /// Write CSV. Fields containing the separator, a quote or a newline are
    /// quoted RFC-4180 style, so to_csv -> read_csv_df round-trips exactly.
    /// `index` writes the row labels as a leading "index" column.
    public fn to_csv(self, path: string, index: bool = false) {
        let sep = ",";
        let lines = list();
        let head = list();
        if index {
            head.push("index");
        }
        let c = 0;
        while c < len(self.col_names) {
            head.push(csv_escape(self.col_names[c], sep));
            c += 1;
        }
        lines.push(head.join(sep));
        let i = 0;
        while i < self.row_count() {
            let cells = list();
            if index {
                cells.push(csv_escape(self.index[i], sep));
            }
            c = 0;
            while c < len(self.col_names) {
                cells.push(csv_escape(self.cols[self.col_names[c]][i], sep));
                c += 1;
            }
            lines.push(cells.join(sep));
            i += 1;
        }
        return write_text_file(path, lines.join("\n") + "\n");
    }

    /// Write JSON ({"columns": [...], "rows": [[...], ...]}).
    public fn to_json(self, path: string) {
        let payload = map(
            "columns", core.copy_list(self.col_names),
            "rows", self.row_values()
        );
        return write_text_file(path, json_stringify(payload));
    }
}

fn append_joined(left, right, li: int, ri: int, right_names: list, out_cols: map) {
    let c = 0;
    while c < len(left.col_names) {
        let name = left.col_names[c];
        out_cols[name].push(left.cols[name][li]);
        c += 1;
    }
    let r = 0;
    while r < len(right_names) {
        let name = right_names[r];
        out_cols[name].push(right.cols[name][ri]);
        r += 1;
    }
}

/// Format one table cell with a custom float precision.
fn df_val(v, precision: int, na: string) -> string {
    if v == null {
        return na;
    }
    if type_of(v) == "float" {
        if is_nan(v) {
            return "nan";
        }
        if v == inf() {
            return "inf";
        }
        if v == -inf() {
            return "-inf";
        }
        return fmt.trim_float(fmt.fmt_float(v, precision));
    }
    if type_of(v) == "int" {
        return string(v);
    }
    return string(v);
}

fn is_nan_checked(v) -> bool {
    if v == null {
        return false;
    }
    if type_of(v) == "float" {
        return is_nan(v);
    }
    return false;
}

// RFC-4180 field escaping for CSV output.
fn csv_escape(v, sep: string) -> string {
    if v == null {
        return "";
    }
    if type_of(v) == "float" {
        if is_nan(v) {
            return "";
        }
    }
    let t = string(v);
    let need = false;
    if t.contains(sep) {
        need = true;
    }
    if t.contains("\"") {
        need = true;
    }
    if t.contains("\n") {
        need = true;
    }
    if t.contains("\r") {
        need = true;
    }
    if need {
        return "\"" + t.replace("\"", "\"\"") + "\"";
    }
    return t;
}

fn write_text_file(path: string, text: string) {
    let res = write_file(path, text);
    if res.is_err() {
        return err("cannot write " + path + ": " + string(res.unwrap_err()));
    }
    return ok(true);
}

// ---------------------------------------------------------------------------
// JSON serialization (no stringify builtin in the stdlib)
// ---------------------------------------------------------------------------

/// Serialize any value (null/bool/int/float/string/list/map) to JSON text.
public fn json_stringify(v) -> string {
    return json_of(v);
}

fn json_of(v) -> string {
    if v == null {
        return "null";
    }
    let t = type_of(v);
    if t == "bool" {
        if v {
            return "true";
        }
        return "false";
    }
    if t == "int" {
        return string(v);
    }
    if t == "float" {
        if is_nan(v) {
            return "null";
        }
        if v == inf() {
            return "null";
        }
        if v == -inf() {
            return "null";
        }
        return string(v);
    }
    if t == "string" {
        return json_quote(string(v));
    }
    if t == "list" {
        let parts = list();
        let i = 0;
        while i < len(v) {
            parts.push(json_of(v[i]));
            i += 1;
        }
        return "[" + parts.join(",") + "]";
    }
    if t == "map" {
        let ks = v.keys();
        let parts = list();
        let i = 0;
        while i < len(ks) {
            parts.push(json_quote(string(ks[i])) + ":" + json_of(v[ks[i]]));
            i += 1;
        }
        return "{" + parts.join(",") + "}";
    }
    // instances & anything else degrade to their string form
    return json_quote(string(v));
}

fn json_quote(s: string) -> string {
    let out = "\"";
    let i = 0;
    let n = len(s);
    while i < n {
        let ch = s.slice(i, i + 1);
        if ch == "\"" {
            out = out + "\\\"";
        } elif ch == "\\" {
            out = out + "\\\\";
        } elif ch == "\n" {
            out = out + "\\n";
        } elif ch == "\t" {
            out = out + "\\t";
        } elif ch == "\r" {
            out = out + "\\r";
        } else {
            out = out + ch;
        }
        i += 1;
    }
    return out + "\"";
}

/// Parse JSON text and build a DataFrame from {"columns", "rows"}.
public fn read_json_df(path: string) {
    let res = read_file(path);
    if res.is_err() {
        return err("cannot read " + path + ": " + string(res.unwrap_err()));
    }
    let text = string(res.unwrap());
    let data = json_parse(text);
    if not data.has("columns") {
        throw "read_json_df: JSON must contain a 'columns' array";
    }
    if not data.has("rows") {
        throw "read_json_df: JSON must contain a 'rows' array";
    }
    return ok(dataframe(list(data["columns"], data["rows"])));
}

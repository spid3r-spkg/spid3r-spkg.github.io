// signal.mt — 1-D signal processing for landlord.
//
// Time-domain tools that complement numerics.mt's FFT:
//   * convolution / cross-correlation with full | same | valid modes
//   * smoothing kernels (moving average / median) and linear detrending
//   * window functions (Hann, Hamming, Blackman, Bartlett, Kaiser)
//   * peak detection, zero crossings, resampling, FFT frequency grids
//
// Everything is O(n * m) direct evaluation on flat lists — no hidden state,
// no FFT size restrictions, identical output on every backend.

import "core" as core;
import { NDArray } from "core";
import "mathf" as mf;

// ---------------------------------------------------------------------------
// 1-D helpers
// ---------------------------------------------------------------------------

fn as_vec(who: string, a) -> list {
    core.check_array_pub(who, a);
    if len(a.shape) != 1 {
        throw who + ": requires a 1-D array, got shape " + core.shape_str(a.shape);
    }
    return a.data;
}

fn check_mode(who: string, mode) -> string {
    let m = mode;
    if m == null {
        return "full";
    }
    if type_of(m) != "string" {
        throw who + ": mode must be \"full\", \"same\" or \"valid\"";
    }
    if m != "full" {
        if m != "same" {
            if m != "valid" {
                throw who + ": mode must be \"full\", \"same\" or \"valid\"";
            }
        }
    }
    return m;
}

// ---------------------------------------------------------------------------
// convolution & correlation
// ---------------------------------------------------------------------------

/// Discrete convolution of two 1-D signals.
///
///   mode "full"  -> length n + m - 1 (default)
///   mode "same"  -> length n, centred on the first signal
///   mode "valid" -> length n - m + 1, no zero padding (n >= m required)
public fn convolution(a, b, mode) {
    let x = as_vec("convolution", a);
    let h = as_vec("convolution", b);
    let md = check_mode("convolution", mode);
    let n = len(x);
    let m = len(h);
    if n == 0 {
        if m == 0 {
            return new NDArray(list(0), list(), "float");
        }
        throw "convolution: first signal is empty";
    }
    if m == 0 {
        throw "convolution: kernel is empty";
    }
    let full_len = n + m - 1;
    let full = list();
    let i = 0;
    while i < full_len {
        full.push(0.0);
        i += 1;
    }
    // full[k] = sum_j x[j] * h[k - j]
    let j = 0;
    while j < n {
        let xv = core.to_float_safe(x[j]);
        if xv != 0.0 {
            let k = 0;
            while k < m {
                full[j + k] += xv * core.to_float_safe(h[k]);
                k += 1;
            }
        }
        j += 1;
    }
    if md == "full" {
        return new NDArray(list(full_len), full, "float");
    }
    if md == "same" {
        let off = (m - 1) / 2;
        let out = list();
        i = 0;
        while i < n {
            out.push(full[off + i]);
            i += 1;
        }
        return new NDArray(list(n), out, "float");
    }
    if m > n {
        throw "convolution: mode \"valid\" needs a kernel no longer than the signal";
    }
    let out2 = list();
    i = 0;
    while i < n - m + 1 {
        out2.push(full[m - 1 + i]);
        i += 1;
    }
    return new NDArray(list(len(out2)), out2, "float");
}

/// Alias of convolution (kernel-first reading).
public fn convolve1d(a, kernel, mode) {
    return convolution(a, kernel, mode);
}

/// Cross-correlation: correlate(a, b)[k] = sum_j a[j + k] * b[j].
/// Same mode semantics as convolution.
public fn correlate(a, b, mode) {
    let x = as_vec("correlate", a);
    let h = as_vec("correlate", b);
    let rev = list();
    let i = len(h) - 1;
    while i >= 0 {
        rev.push(h[i]);
        i -= 1;
    }
    return convolution(new NDArray(list(len(x)), core.copy_list(x), "float"),
                       new NDArray(list(len(rev)), rev, "float"), mode);
}

// ---------------------------------------------------------------------------
// smoothing
// ---------------------------------------------------------------------------

/// Moving median over a window of `k` samples (odd k recommended; edges use
/// the truncated window). Returns the same length as the input.
public fn moving_median(a, k: int) {
    let x = as_vec("moving_median", a);
    if k <= 0 {
        throw "moving_median: window must be positive";
    }
    let n = len(x);
    let data = list();
    let i = 0;
    while i < n {
        let lo = i - k / 2;
        if lo < 0 {
            lo = 0;
        }
        let hi = lo + k;
        if hi > n {
            hi = n;
        }
        let vals = list();
        let j = lo;
        while j < hi {
            vals.push(core.to_float_safe(x[j]));
            j += 1;
        }
        // insertion sort, then take the middle element
        let s = 1;
        while s < len(vals) {
            let v = vals[s];
            let t = s - 1;
            while t >= 0 {
                if vals[t] > v {
                    vals[t + 1] = vals[t];
                    t -= 1;
                } else {
                    break;
                }
            }
            vals[t + 1] = v;
            s += 1;
        }
        let m = len(vals);
        if m == 0 {
            data.push(nan());
        } elif m % 2 == 1 {
            data.push(vals[m / 2]);
        } else {
            data.push((vals[m / 2 - 1] + vals[m / 2]) / 2.0);
        }
        i += 1;
    }
    return new NDArray(list(n), data, "float");
}

/// Remove a least-squares linear trend (y = m x + b fitted over x = 0..n-1).
public fn detrend(a) {
    let x = as_vec("detrend", a);
    let n = len(x);
    if n < 2 {
        return new NDArray(list(n), core.copy_list(x), "float");
    }
    let sx = 0.0;
    let sy = 0.0;
    let sxx = 0.0;
    let sxy = 0.0;
    let i = 0;
    while i < n {
        let xv = float(i);
        let yv = core.to_float_safe(x[i]);
        sx += xv;
        sy += yv;
        sxx += xv * xv;
        sxy += xv * yv;
        i += 1;
    }
    let denom = float(n) * sxx - sx * sx;
    let slope = 0.0;
    let intercept = sy / float(n);
    if denom != 0.0 {
        slope = (float(n) * sxy - sx * sy) / denom;
        intercept = (sy - slope * sx) / float(n);
    }
    let data = list();
    i = 0;
    while i < n {
        data.push(core.to_float_safe(x[i]) - (slope * float(i) + intercept));
        i += 1;
    }
    return new NDArray(list(n), data, "float");
}

// ---------------------------------------------------------------------------
// window functions
// ---------------------------------------------------------------------------

/// Window by name: "hann" | "hamming" | "blackman" | "bartlett" | "kaiser".
/// Kaiser takes `beta` (default 8.6, the classic 60 dB setting).
public fn window(kind: string, n: int, beta: float = 8.6) {
    if kind == "hann" {
        return hann(n);
    }
    if kind == "hamming" {
        return hamming(n);
    }
    if kind == "blackman" {
        return blackman(n);
    }
    if kind == "bartlett" {
        return bartlett(n);
    }
    if kind == "kaiser" {
        return kaiser(n, beta);
    }
    throw "window: unknown window '" + kind + "' (hann/hamming/blackman/bartlett/kaiser)";
}

/// Hann window: 0.5 - 0.5 cos(2 pi i / (n - 1)).
public fn hann(n: int) {
    return cosine_window("hann", n, 0.5, 0.5, 0.0);
}

/// Hamming window: 0.54 - 0.46 cos(2 pi i / (n - 1)).
public fn hamming(n: int) {
    return cosine_window("hamming", n, 0.54, 0.46, 0.0);
}

/// Blackman window: 0.42 - 0.5 cos + 0.08 cos(4 pi i / (n - 1)).
public fn blackman(n: int) {
    return cosine_window("blackman", n, 0.42, 0.5, 0.08);
}

fn cosine_window(who: string, n: int, a0: float, a1: float, a2: float) {
    if n < 0 {
        throw who + ": length must be >= 0";
    }
    let data = list();
    if n == 0 {
        return new NDArray(list(0), data, "float");
    }
    if n == 1 {
        data.push(1.0);
        return new NDArray(list(1), data, "float");
    }
    let denom = float(n - 1);
    let i = 0;
    while i < n {
        let ang = 2.0 * core.PI * float(i) / denom;
        let v = a0 - a1 * mf.m_cos(ang);
        if a2 != 0.0 {
            v += a2 * mf.m_cos(2.0 * ang);
        }
        // clamp the analytic zero crossings so windows render as 0.0, not -0.0
        if mf.m_abs(v) < 1.0e-12 {
            v = 0.0;
        }
        data.push(v);
        i += 1;
    }
    return new NDArray(list(n), data, "float");
}

/// Bartlett (triangular) window.
public fn bartlett(n: int) {
    if n < 0 {
        throw "bartlett: length must be >= 0";
    }
    let data = list();
    if n == 0 {
        return new NDArray(list(0), data, "float");
    }
    if n == 1 {
        data.push(1.0);
        return new NDArray(list(1), data, "float");
    }
    let denom = float(n - 1);
    let i = 0;
    while i < n {
        let t = 2.0 * float(i) / denom - 1.0;
        let v = 1.0 - mf.m_abs(t);
        data.push(v);
        i += 1;
    }
    return new NDArray(list(n), data, "float");
}

/// Modified Bessel function of the first kind, order 0 (power series).
public fn bessel_i0(x: float) -> float {
    let half = x / 2.0;
    let term = 1.0;
    let sum = 1.0;
    let k = 1;
    while k < 60 {
        term = term * (half / float(k)) * (half / float(k));
        sum += term;
        if term < 1.0e-18 * sum {
            break;
        }
        k += 1;
    }
    return sum;
}

/// Kaiser window with shape parameter `beta`.
public fn kaiser(n: int, beta: float = 8.6) {
    if n < 0 {
        throw "kaiser: length must be >= 0";
    }
    let data = list();
    if n == 0 {
        return new NDArray(list(0), data, "float");
    }
    if n == 1 {
        data.push(1.0);
        return new NDArray(list(1), data, "float");
    }
    let denom = float(n - 1);
    let i0b = bessel_i0(beta);
    let i = 0;
    while i < n {
        let t = 2.0 * float(i) / denom - 1.0;
        let r = 1.0 - t * t;
        let arg = 0.0;
        if r > 0.0 {
            arg = beta * mf.m_sqrt(r);
        }
        data.push(bessel_i0(arg) / i0b);
        i += 1;
    }
    return new NDArray(list(n), data, "float");
}

// ---------------------------------------------------------------------------
// feature detection
// ---------------------------------------------------------------------------

/// Local maxima of a 1-D signal.
///
///   min_height    optional absolute height floor (null = none)
///   min_distance  minimum spacing between accepted peaks (default 1)
///
/// Returns ok(map("indices", int NDArray, "heights", float NDArray)).
public fn find_peaks(a, min_height, min_distance: int = 1) {
    let x = as_vec("find_peaks", a);
    if min_distance < 1 {
        throw "find_peaks: min_distance must be >= 1";
    }
    let n = len(x);
    let idx = list();
    let hts = list();
    let last = -min_distance;
    let i = 1;
    while i < n - 1 {
        let v = core.to_float_safe(x[i]);
        let left = core.to_float_safe(x[i - 1]);
        let right = core.to_float_safe(x[i + 1]);
        let is_peak = false;
        if v > left {
            if v >= right {
                is_peak = true;
            }
        }
        if is_peak {
            if min_height != null {
                if v < min_height {
                    is_peak = false;
                }
            }
        }
        if is_peak {
            if i - last >= min_distance {
                idx.push(i);
                hts.push(v);
                last = i;
            }
        }
        i += 1;
    }
    return ok(map(
        "indices", new NDArray(list(len(idx)), idx, "int"),
        "heights", new NDArray(list(len(hts)), hts, "float")
    ));
}

/// Number of sign changes in a 1-D signal (zeros are skipped).
public fn zero_crossings(a) -> int {
    let x = as_vec("zero_crossings", a);
    let count = 0;
    let prev = 0.0;
    let have = false;
    let i = 0;
    while i < len(x) {
        let v = core.to_float_safe(x[i]);
        if v != 0.0 {
            if have {
                if v > 0.0 {
                    if prev < 0.0 {
                        count += 1;
                    }
                } else {
                    if prev > 0.0 {
                        count += 1;
                    }
                }
            }
            prev = v;
            have = true;
        }
        i += 1;
    }
    return count;
}

// ---------------------------------------------------------------------------
// resampling & frequency grids
// ---------------------------------------------------------------------------

/// Resample a 1-D signal to `n` points by linear interpolation.
public fn resample_linear(a, n: int) {
    let x = as_vec("resample_linear", a);
    if n < 0 {
        throw "resample_linear: n must be >= 0";
    }
    let m = len(x);
    let data = list();
    if n == 0 {
        return new NDArray(list(0), data, "float");
    }
    if m == 0 {
        throw "resample_linear: cannot resample an empty signal";
    }
    if m == 1 {
        let i = 0;
        while i < n {
            data.push(core.to_float_safe(x[0]));
            i += 1;
        }
        return new NDArray(list(n), data, "float");
    }
    let span = float(m - 1);
    let i2 = 0;
    while i2 < n {
        let pos = 0.0;
        if n > 1 {
            pos = span * float(i2) / float(n - 1);
        }
        let lo = int(mf.m_floor(pos));
        if lo >= m - 1 {
            data.push(core.to_float_safe(x[m - 1]));
        } else {
            let frac = pos - float(lo);
            let y0 = core.to_float_safe(x[lo]);
            let y1 = core.to_float_safe(x[lo + 1]);
            data.push(y0 + (y1 - y0) * frac);
        }
        i2 += 1;
    }
    return new NDArray(list(n), data, "float");
}

/// FFT sample frequencies (numpy.fft.fftfreq layout): k / (n * d) for
/// k = 0..n/2-1, then the negative half. `d` is the sample spacing.
public fn fft_freq(n: int, d: float = 1.0) {
    if n <= 0 {
        throw "fft_freq: n must be positive";
    }
    if d == 0.0 {
        throw "fft_freq: sample spacing must be non-zero";
    }
    let half = (n + 1) / 2;
    let data = list();
    let i = 0;
    while i < n {
        let k = i;
        if i >= half {
            k = i - n;
        }
        data.push(float(k) / (float(n) * d));
        i += 1;
    }
    return new NDArray(list(n), data, "float");
}

/// Root-mean-square of a 1-D signal.
public fn rms(a) -> float {
    let x = as_vec("rms", a);
    if len(x) == 0 {
        return nan();
    }
    let acc = 0.0;
    let i = 0;
    while i < len(x) {
        let v = core.to_float_safe(x[i]);
        acc += v * v;
        i += 1;
    }
    return mf.m_sqrt(acc / float(len(x)));
}

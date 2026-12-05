// fftx.mt — the multi-dimensional FFT surface.
//
// numerics.mt owns the 1-D engine (fft, ifft, fft_any_len, rfft, fft2,
// fftshift). This module generalises it to arbitrary dimensionality and adds
// the real-input and frequency-grid helpers numpy exposes:
//
//   fftn / ifftn        N-dimensional complex transform
//   rfftn / irfftn      N-dimensional transform of real input
//   hfft / ihfft        Hermitian (half-spectrum) transform pair
//   fftfreq / rfftfreq  sample frequencies
//
// Complex data uses landlord's established layout: a trailing axis of length 2
// holding (real, imaginary) — the same convention as fft_any_len and fft2.

import "core" as core;
import "numerics" as num;
import { NDArray } from "core";

// ---------------------------------------------------------------------------
// complex helpers
// ---------------------------------------------------------------------------

/// Split a (..., 2) array into real and imaginary flat lists.
public fn split_complex(c) {
    core.check_array_pub("split_complex", c);
    if len(c.shape) < 1 or c.shape[len(c.shape) - 1] != 2 {
        throw "complex array must have a trailing axis of length 2 (re, im)";
    }
    let n = c.size() / 2;
    let re = list();
    let im = list();
    let i = 0;
    while i < n {
        re.push(core.to_float_safe(c.data[i * 2]));
        im.push(core.to_float_safe(c.data[i * 2 + 1]));
        i += 1;
    }
    return list(re, im);
}

/// Interleave real and imaginary lists into a (..., 2) array.
public fn join_complex(re: list, im: list, shape: list) {
    let data = list();
    let i = 0;
    while i < len(re) {
        data.push(re[i]);
        data.push(im[i]);
        i += 1;
    }
    let out_shape = core.copy_list(shape);
    out_shape.push(2);
    return new NDArray(out_shape, data, "float", "float64");
}

// One complex line transform; inverse conjugates, transforms, conjugates, /n.
fn transform_line(re: list, im: list, inverse: bool) -> list {
    let n = len(re);
    if not inverse {
        return num.fft_any(re, im);
    }
    let cr = list();
    let ci = list();
    let i = 0;
    while i < n {
        cr.push(re[i]);
        ci.push(-im[i]);
        i += 1;
    }
    let res = num.fft_any(cr, ci);
    let out_re = list();
    let out_im = list();
    i = 0;
    while i < n {
        out_re.push(res[0][i] / float(n));
        out_im.push(-res[1][i] / float(n));
        i += 1;
    }
    return list(out_re, out_im);
}

// Transform every 1-D line of `shape` along `ax`, in place on the lists.
fn transform_axis(re: list, im: list, shape: list, ax: int, inverse: bool) {
    let nd = len(shape);
    let outer = 1;
    let i = 0;
    while i < ax {
        outer *= shape[i];
        i += 1;
    }
    let n = shape[ax];
    let inner = 1;
    i = ax + 1;
    while i < nd {
        inner *= shape[i];
        i += 1;
    }
    let o = 0;
    while o < outer {
        let j = 0;
        while j < inner {
            let lr = list();
            let li = list();
            let k = 0;
            while k < n {
                let p = (o * n + k) * inner + j;
                lr.push(re[p]);
                li.push(im[p]);
                k += 1;
            }
            let res = transform_line(lr, li, inverse);
            k = 0;
            while k < n {
                let p = (o * n + k) * inner + j;
                re[p] = res[0][k];
                im[p] = res[1][k];
                k += 1;
            }
            j += 1;
        }
        o += 1;
    }
}

fn axis_list(axes, nd: int) -> list {
    if axes == null {
        let all = list();
        let i = 0;
        while i < nd {
            all.push(i);
            i += 1;
        }
        return all;
    }
    let out = list();
    let i = 0;
    while i < len(axes) {
        let ax = axes[i];
        if ax < 0 {
            ax += nd;
        }
        if ax < 0 or ax >= nd {
            throw "fft: axis out of range";
        }
        out.push(ax);
        i += 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// N-dimensional transforms
// ---------------------------------------------------------------------------

/// N-dimensional discrete Fourier transform (numpy fftn).
///
/// The result has shape `a.shape + (2,)`; the trailing axis is (re, im).
public fn fftn(a, axes = null) {
    core.check_array_pub("fftn", a);
    let shape = core.copy_list(a.shape);
    let re = list();
    let im = list();
    let i = 0;
    while i < len(a.data) {
        re.push(core.to_float_safe(a.data[i]));
        im.push(0.0);
        i += 1;
    }
    let ax = axis_list(axes, len(shape));
    let k = 0;
    while k < len(ax) {
        transform_axis(re, im, shape, ax[k], false);
        k += 1;
    }
    return join_complex(re, im, shape);
}

/// Inverse N-dimensional transform; input must be a (..., 2) complex array.
public fn ifftn(c, axes = null) {
    core.check_array_pub("ifftn", c);
    let parts = split_complex(c);
    let shape = core.copy_list(c.shape);
    shape.pop();
    let ax = axis_list(axes, len(shape));
    let k = 0;
    while k < len(ax) {
        transform_axis(parts[0], parts[1], shape, ax[k], true);
        k += 1;
    }
    return join_complex(parts[0], parts[1], shape);
}

/// N-dimensional transform of a real array: full FFT on every axis but the
/// last, real FFT on the last one (numpy rfftn).
///
/// Output shape: `a.shape[0:-1] + (a.shape[-1]/2 + 1,) + (2,)`.
public fn rfftn(a, axes = null) {
    core.check_array_pub("rfftn", a);
    let shape = core.copy_list(a.shape);
    let nd = len(shape);
    if nd == 0 {
        throw "rfftn: input must have at least one dimension";
    }
    let ax = axis_list(axes, nd);
    let re = list();
    let im = list();
    let i = 0;
    while i < len(a.data) {
        re.push(core.to_float_safe(a.data[i]));
        im.push(0.0);
        i += 1;
    }
    // every axis except the last one: ordinary complex FFT
    let k = 0;
    while k < len(ax) {
        if ax[k] != nd - 1 {
            transform_axis(re, im, shape, ax[k], false);
        }
        k += 1;
    }
    // last axis: keep the non-redundant half
    let half = shape[nd - 1] / 2 + 1;
    let outer = 1;
    i = 0;
    while i < nd - 1 {
        outer *= shape[i];
        i += 1;
    }
    let out_re = list();
    let out_im = list();
    let o = 0;
    while o < outer {
        let lr = list();
        let li = list();
        i = 0;
        while i < shape[nd - 1] {
            lr.push(re[o * shape[nd - 1] + i]);
            li.push(im[o * shape[nd - 1] + i]);
            i += 1;
        }
        let res = num.fft_any(lr, li);
        i = 0;
        while i < half {
            out_re.push(res[0][i]);
            out_im.push(res[1][i]);
            i += 1;
        }
        o += 1;
    }
    let out_shape = list();
    i = 0;
    while i < nd - 1 {
        out_shape.push(shape[i]);
        i += 1;
    }
    out_shape.push(half);
    return join_complex(out_re, out_im, out_shape);
}

/// Inverse of `rfftn`: returns the real array of shape `s` (numpy irfftn).
public fn irfftn(c, s = null, axes = null) {
    core.check_array_pub("irfftn", c);
    let parts = split_complex(c);
    let cshape = core.copy_list(c.shape);
    cshape.pop();
    let nd = len(cshape);
    let half = cshape[nd - 1];
    let full_n = 2 * (half - 1);
    if s != null {
        full_n = s[len(s) - 1];
    }
    let outer = 1;
    let i = 0;
    while i < nd - 1 {
        outer *= cshape[i];
        i += 1;
    }
    // rebuild the full Hermitian spectrum along the last axis
    let re = list();
    let im = list();
    let o = 0;
    while o < outer {
        let k = 0;
        while k < full_n {
            let src = k;
            let conj = false;
            if k >= half {
                src = full_n - k;
                conj = true;
            }
            let r = parts[0][o * half + src];
            let m = parts[1][o * half + src];
            if conj {
                m = -m;
            }
            // the Nyquist bin of an even-length real signal must be real;
            // numpy silently drops any imaginary part there
            if full_n % 2 == 0 and k == full_n / 2 {
                m = 0.0;
            }
            re.push(r);
            im.push(m);
            k += 1;
        }
        o += 1;
    }
    let shape = list();
    i = 0;
    while i < nd - 1 {
        shape.push(cshape[i]);
        i += 1;
    }
    shape.push(full_n);
    let ax = axis_list(axes, nd);
    let k2 = 0;
    while k2 < len(ax) {
        transform_axis(re, im, shape, ax[k2], true);
        k2 += 1;
    }
    let data = list();
    i = 0;
    while i < len(re) {
        data.push(re[i]);
        i += 1;
    }
    return new NDArray(shape, data, "float", "float64");
}

/// Inverse real FFT of a 1-D half spectrum (numpy irfft).
///
/// `c` is a (m, 2) complex array; the result has `n` real samples, defaulting
/// to `2 * (m - 1)` as numpy does.
public fn irfft(c, n = null) {
    core.check_array_pub("irfft", c);
    if len(c.shape) != 2 or c.shape[1] != 2 {
        throw "irfft: input must be a (m, 2) complex array";
    }
    let s = null;
    if n != null {
        s = list(n);
    }
    return irfftn(c, s, null);
}

/// Inverse 2-D transform (numpy ifft2); input is a (rows, cols, 2) array.
public fn ifft2(c) {
    core.check_array_pub("ifft2", c);
    if len(c.shape) != 3 or c.shape[2] != 2 {
        throw "ifft2: input must be a (rows, cols, 2) complex array";
    }
    return ifftn(c, null);
}

/// 2-D transform of a real array (numpy rfft2): full FFT down the columns,
/// real FFT along the last axis. Output shape is (rows, cols/2 + 1, 2).
public fn rfft2(a) {
    core.check_array_pub("rfft2", a);
    if len(a.shape) != 2 {
        throw "rfft2: requires a 2-D array";
    }
    return rfftn(a, null);
}

/// Inverse of `rfft2` (numpy irfft2); `s` optionally gives the full shape.
public fn irfft2(c, s = null) {
    core.check_array_pub("irfft2", c);
    if len(c.shape) != 3 or c.shape[2] != 2 {
        throw "irfft2: input must be a (rows, cols, 2) complex array";
    }
    return irfftn(c, s, null);
}

/// FFT of a Hermitian (real-spectrum) signal (numpy hfft).
public fn hfft(a, n = null) {
    core.check_array_pub("hfft", a);
    let m = a.size();
    let full = 2 * (m - 1);
    if n != null {
        full = n;
    }
    let re = list();
    let im = list();
    let k = 0;
    while k < full {
        let src = k;
        if k >= m {
            src = full - k;
        }
        // the spectrum is Hermitian and real, so the mirror images are equal
        re.push(core.to_float_safe(a.data[src]));
        im.push(0.0);
        k += 1;
    }
    // numpy's hfft is the unnormalised inverse, so the 1/n of the inverse
    // transform is cancelled out again
    let res = transform_line(re, im, true);
    let data = list();
    let i = 0;
    while i < len(res[0]) {
        data.push(res[0][i] * float(full));
        i += 1;
    }
    return new NDArray(list(full), data, "float", "float64");
}

/// Forward transform whose output is the conjugate of a half spectrum
/// (numpy ihfft): useful for round-tripping `hfft`.
public fn ihfft(a, n = null) {
    core.check_array_pub("ihfft", a);
    let m = a.shape[0];
    if n != null {
        m = n;
    }
    let re = list();
    let im = list();
    let i = 0;
    while i < m {
        re.push(core.to_float_safe(a.data[i]));
        im.push(0.0);
        i += 1;
    }
    let res = num.fft_any(re, im);
    let half = m / 2 + 1;
    let out = list();
    let k = 0;
    while k < half {
        out.push(res[0][k] / float(m));
        out.push(-res[1][k] / float(m));
        k += 1;
    }
    return new NDArray(list(half, 2), out, "float", "float64");
}

// ---------------------------------------------------------------------------
// frequency grids
// ---------------------------------------------------------------------------

/// Sample frequencies of an n-point transform with spacing d (numpy fftfreq).
public fn fftfreq(n: int, d: float = 1.0) {
    if n <= 0 {
        throw "fftfreq: n must be positive";
    }
    let data = list();
    let half = (n - 1) / 2 + 1;
    let i = 0;
    while i < n {
        let k = i;
        if i >= half {
            k = i - n;
        }
        data.push(float(k) / (float(n) * d));
        i += 1;
    }
    return new NDArray(list(n), data, "float", "float64");
}

/// Sample frequencies of a real transform: n/2+1 non-negative bins.
public fn rfftfreq(n: int, d: float = 1.0) {
    if n <= 0 {
        throw "rfftfreq: n must be positive";
    }
    let half = n / 2 + 1;
    let data = list();
    let i = 0;
    while i < half {
        data.push(float(i) / (float(n) * d));
        i += 1;
    }
    return new NDArray(list(half), data, "float", "float64");
}

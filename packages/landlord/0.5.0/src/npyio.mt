// npyio.mt — NumPy file formats and plain-text tables.
//
// The runtime exposes byte-level file IO (read_bytes/write_bytes, hex_decode,
// float_bits/bits_float), so landlord can speak the real .npy container
// instead of a private JSON format:
//
//   save / load              .npy, any shape, float64/32, int64/32/16/8,
//                            uint8, bool
//   savez / load_npz         .npz archives (zip of .npy members)
//   loadtxt / savetxt        whitespace- or delimiter-separated text
//
// Layout follows the public numpy spec: magic "\x93NUMPY", version 1.0, a
// little-endian uint16 header length, a Python-dict header padded to a 64-byte
// boundary, then raw little-endian data.
//
// The writer is byte-exact, so files load in numpy and files written by numpy
// load here. Fortran-order arrays are rejected on read (landlord is row-major).

import "core" as core;
import "creation" as cr;
import { NDArray } from "core";

const HEX_DIGITS: string = "0123456789abcdef";

// ---------------------------------------------------------------------------
// byte plumbing
// ---------------------------------------------------------------------------

fn hex_byte(v: int) -> string {
    let b = bit_and(v, 255);
    return HEX_DIGITS[b / 16] + HEX_DIGITS[b % 16];
}

fn hex_text(s: string) -> string {
    let out = list();
    let i = 0;
    while i < len(s) {
        out.push(hex_byte(ord(s[i])));
        i += 1;
    }
    return join(out, "");
}

fn hex_uint16(v: int) -> string {
    return hex_byte(v % 256) + hex_byte((v / 256) % 256);
}

// Little-endian bytes of an int of `width` bytes, as hex text.
fn hex_int(v: int, width: int) -> string {
    let out = "";
    let i = 0;
    while i < width {
        out = out + hex_byte(shr(v, 8 * i));
        i += 1;
    }
    return out;
}

// One scalar as hex text in the container dtype `canon`.
fn hex_scalar(v, canon: string) -> string {
    let width = core.dtype_bits(canon) / 8;
    if canon == "bool" {
        if core.truthy(v) {
            return "01";
        }
        return "00";
    }
    if canon[0] == "f" {
        if canon == "float32" {
            return hex_int(float32_bits(core.to_float_safe(v)), 4);
        }
        if canon == "float16" {
            // stored as float32 to stay lossless
            return hex_int(float32_bits(core.to_float_safe(v)), 4);
        }
        return hex_int(float_bits(core.to_float_safe(v)), 8);
    }
    let iv = 0;
    try {
        iv = int(v);
    } catch (_e) {
        iv = 0;
    }
    return hex_int(iv, width);
}

/// numpy descr string for a canonical dtype.
public fn descr_of(canon: string) -> string {
    if canon == "bool" {
        return "|b1";
    }
    if canon == "float64" {
        return "<f8";
    }
    if canon == "float32" {
        return "<f4";
    }
    if canon == "float16" {
        return "<f4";
    }
    if canon == "int64" {
        return "<i8";
    }
    if canon == "int32" {
        return "<i4";
    }
    if canon == "int16" {
        return "<i2";
    }
    if canon == "int8" {
        return "<i1";
    }
    if canon == "uint64" {
        return "<u8";
    }
    if canon == "uint32" {
        return "<u4";
    }
    if canon == "uint16" {
        return "<u2";
    }
    if canon == "uint8" {
        return "<u1";
    }
    throw "npy: unsupported dtype " + canon;
}

/// Canonical dtype for a numpy descr string.
public fn dtype_of_descr(descr: string) -> string {
    let d = descr;
    if d.starts_with(">") {
        throw "npy: big-endian files are not supported (descr " + descr + ")";
    }
    if d == "|b1" or d == "|b" {
        return "bool";
    }
    if d.ends_with("f8") {
        return "float64";
    }
    if d.ends_with("f4") {
        return "float32";
    }
    if d.ends_with("f2") {
        return "float16";
    }
    if d.ends_with("i8") {
        return "int64";
    }
    if d.ends_with("i4") {
        return "int32";
    }
    if d.ends_with("i2") {
        return "int16";
    }
    if d.ends_with("i1") {
        return "int8";
    }
    if d.ends_with("u8") {
        return "uint64";
    }
    if d.ends_with("u4") {
        return "uint32";
    }
    if d.ends_with("u2") {
        return "uint16";
    }
    if d.ends_with("u1") {
        return "uint8";
    }
    throw "npy: unsupported descr " + descr;
}

// ---------------------------------------------------------------------------
// .npy encoding
// ---------------------------------------------------------------------------

/// Hex text of a complete .npy file for `a`.
public fn npy_hex(a) {
    core.check_array_pub("save", a);
    let canon = core.dtype_of(a);
    if canon == "float16" {
        canon = "float32";
    }
    let descr = descr_of(canon);
    let shape = a.shape;
    let head = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape_repr(shape) + ", }";
    // pad so that magic + version + length + header is a multiple of 64
    let used = 10 + len(head) + 1;
    let pad = 64 - (used % 64);
    if pad == 64 {
        pad = 0;
    }
    let i = 0;
    while i < pad {
        head = head + " ";
        i += 1;
    }
    head = head + "\n";
    if len(head) > 65535 {
        throw "save: header too long";
    }
    let parts = list();
    parts.push("934e554d5059");          // \x93NUMPY
    parts.push("0100");                   // version 1.0
    parts.push(hex_uint16(len(head)));    // header length, little-endian
    parts.push(hex_text(head));
    i = 0;
    while i < len(a.data) {
        parts.push(hex_scalar(a.data[i], canon));
        i += 1;
    }
    return join(parts, "");
}

fn shape_repr(shape: list) -> string {
    if len(shape) == 0 {
        return "()";
    }
    if len(shape) == 1 {
        return "(" + string(shape[0]) + ",)";
    }
    let out = "(";
    let i = 0;
    while i < len(shape) {
        if i > 0 {
            out = out + ", ";
        }
        out = out + string(shape[i]);
        i += 1;
    }
    return out + ")";
}

// ---------------------------------------------------------------------------
// .npy decoding
// ---------------------------------------------------------------------------

/// Decode a .npy file held in memory as a bytes value.
public fn parse_npy(buf) {
    let magic = list(147, 78, 85, 77, 80, 89);
    let i = 0;
    while i < 6 {
        if buf[i] != magic[i] {
            throw "npy: not a .npy file (bad magic)";
        }
        i += 1;
    }
    let hlen = buf[8] + buf[9] * 256;
    let start = 10 + hlen;
    let head = "";
    i = 0;
    while i < hlen {
        head = head + chr(buf[10 + i]);
        i += 1;
    }
    let descr = field_of(head, "'descr': '");
    let order = field_of(head, "'fortran_order': ");
    if order.starts_with("True") {
        throw "npy: Fortran-order arrays are not supported";
    }
    let canon = dtype_of_descr(descr);
    let shape = parse_shape(field_of(head, "'shape': "));
    let total = 1;
    i = 0;
    while i < len(shape) {
        total *= shape[i];
        i += 1;
    }
    let width = core.dtype_bits(canon) / 8;
    if canon == "float16" {
        width = 2;
    }
    let avail = (len(buf) - start) / width;
    if avail < total {
        throw "npy: file holds " + string(avail) + " values, header promises " + string(total);
    }
    let data = list();
    i = 0;
    while i < total {
        data.push(cr.decode_at(buf, start + i * width, canon));
        i += 1;
    }
    return new NDArray(shape, data, cr.storage_of(canon), canon);
}

// Value following `key` in the header dict, up to the next quote/brace.
fn field_of(head: string, key: string) -> string {
    let parts = head.split(key);
    if len(parts) < 2 {
        throw "npy: header is missing " + key;
    }
    let rest = parts[1];
    if key.ends_with("'") {
        return rest.split("'")[0];
    }
    if key.ends_with(": ") and rest.starts_with("(") {
        return "(" + rest.split(")")[0] + ")";
    }
    return rest.split(",")[0].trim();
}

fn parse_shape(text: string) -> list {
    let body = text.replace("(", "").replace(")", "").trim();
    let shape = list();
    if len(body) == 0 {
        return shape;
    }
    let bits = body.split(",");
    let i = 0;
    while i < len(bits) {
        let piece = bits[i].trim();
        if len(piece) > 0 {
            shape.push(int(piece));
        }
        i += 1;
    }
    return shape;
}

// ---------------------------------------------------------------------------
// public file API
// ---------------------------------------------------------------------------

/// Write an array to a .npy file (numpy save).
public fn save(path: string, a) {
    let bytes = hex_decode(npy_hex(a));
    let res = write_bytes(path, bytes);
    if res.is_err() {
        throw "save: cannot write " + path + ": " + string(res);
    }
    return ok(null);
}

/// Read an array from a .npy file (numpy load, .npy only).
public fn load(path: string) {
    let res = read_bytes(path);
    if res.is_err() {
        return res;
    }
    return ok(parse_npy(res.unwrap()));
}

/// Write several arrays to a .npz archive (numpy savez).
///
/// `arrays` is a map of name -> NDArray. Members are stored as `<name>.npy`,
/// exactly like numpy, so numpy.load reads the result.
public fn savez(path: string, arrays: map) {
    let names = arrays.keys();
    let entries = list();
    let i = 0;
    while i < len(names) {
        let name = names[i];
        let arr = arrays[name];
        let member = name;
        if not member.ends_with(".npy") {
            member = member + ".npy";
        }
        entries.push(map(
            "name", member,
            "data", hex_decode(npy_hex(arr))
        ));
        i += 1;
    }
    let archive = zip_create(entries);
    let res = write_bytes(path, archive);
    if res.is_err() {
        throw "savez: cannot write " + path + ": " + string(res);
    }
    return ok(null);
}

/// `savez` under numpy's compressed spelling.
///
/// The runtime's zip writer stores members without deflate, so this is
/// byte-identical to `savez`; the name exists for API compatibility.
public fn savez_compressed(path: string, arrays: map) {
    return savez(path, arrays);
}

/// Read every array from a .npz archive.
///
/// Returns a map of name -> NDArray with the `.npy` suffix stripped.
public fn load_npz(path: string) {
    let res = read_bytes(path);
    if res.is_err() {
        return res;
    }
    let listed = zip_read(res.unwrap());
    if listed.is_err() {
        return listed;
    }
    let members = listed.unwrap();
    let out = map();
    let names = members.keys();
    let i = 0;
    while i < len(names) {
        let name = names[i];
        let key = name;
        if key.ends_with(".npy") {
            key = key.replace(".npy", "");
        }
        out[key] = parse_npy(members[name]);
        i += 1;
    }
    return ok(out);
}

// ---------------------------------------------------------------------------
// text tables
// ---------------------------------------------------------------------------

/// Read a whitespace- or delimiter-separated numeric table (numpy loadtxt).
///
/// Blank lines and lines starting with `#` are skipped. Rows must have equal
/// length; a single row returns a 1-D array, several rows a 2-D array.
public fn loadtxt(path: string, delimiter = null, skiprows: int = 0, dtype: string = "float64") {
    let text = read_file(path).unwrap();
    let lines = text.split("\n");
    let rows = list();
    let width = -1;
    let i = 0;
    while i < len(lines) {
        let raw = lines[i];
        i += 1;
        if i <= skiprows {
            continue;
        }
        let line = raw.trim();
        if len(line) == 0 {
            continue;
        }
        if line.starts_with("#") {
            continue;
        }
        let cells = list();
        if delimiter == null {
            cells = split_ws(line);
        } else {
            let bits = line.split(delimiter);
            let k = 0;
            while k < len(bits) {
                cells.push(bits[k].trim());
                k += 1;
            }
        }
        if width < 0 {
            width = len(cells);
        } elif len(cells) != width {
            throw "loadtxt: line " + string(i) + " has " + string(len(cells)) + " columns, expected " + string(width);
        }
        rows.push(cells);
    }
    if len(rows) == 0 {
        return new NDArray(list(0), list(), "float", "float64");
    }
    let flat = list();
    i = 0;
    while i < len(rows) {
        let k = 0;
        while k < width {
            flat.push(core.to_float_safe(rows[i][k]));
            k += 1;
        }
        i += 1;
    }
    let arr = core.array(flat, null);
    if len(rows) == 1 {
        return core.astype(arr, dtype);
    }
    return core.astype(arr.reshape(list(len(rows), width)), dtype);
}

fn split_ws(line: string) -> list {
    let out = list();
    let cur = "";
    let i = 0;
    while i < len(line) {
        let ch = line[i];
        if ch == " " or ch == "\t" or ch == "," {
            if len(cur) > 0 {
                out.push(cur);
                cur = "";
            }
        } else {
            cur = cur + ch;
        }
        i += 1;
    }
    if len(cur) > 0 {
        out.push(cur);
    }
    return out;
}

/// Write an array as a text table (numpy savetxt).
///
/// fmt is a printf-style pattern such as "%.6f"; 1-D arrays write one value
/// per line, 2-D arrays one row per line.
public fn savetxt(path: string, a, fmt: string = "%.6f", delimiter: string = " ") {
    core.check_array_pub("savetxt", a);
    let out = "";
    if len(a.shape) == 1 {
        let i = 0;
        while i < len(a.data) {
            out = out + format_cell(a.data[i], fmt) + "\n";
            i += 1;
        }
    } else {
        let cols = a.shape[len(a.shape) - 1];
        let rows = a.size() / cols;
        let r = 0;
        while r < rows {
            let line = "";
            let c = 0;
            while c < cols {
                if c > 0 {
                    line = line + delimiter;
                }
                line = line + format_cell(a.data[r * cols + c], fmt);
                c += 1;
            }
            out = out + line + "\n";
            r += 1;
        }
    }
    write_file(path, out);
    return ok(null);
}

fn format_cell(v, fmt: string) -> string {
    if fmt == "%d" {
        return string(int(v));
    }
    let digits = 6;
    if fmt.starts_with("%.") {
        let body = fmt.replace("%.", "").replace("f", "").replace("e", "").replace("g", "");
        digits = int(body);
    }
    return to_fixed(core.to_float_safe(v), digits);
}

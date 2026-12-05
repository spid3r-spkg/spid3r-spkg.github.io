# spdf for Spid3r

**PDF writing, the Spid3r way.** `spdf` turns a document map built in plain
Spid3r code into a finished, spec-compliant PDF file: page model, the 14
standard base-14 fonts, text and vector-graphics operators, FlateDecode
(zlib) compressed content streams and a byte-exact classic xref table.

```
spkg install spdf              # version 0.2.0
```

There is deliberately **no third-party code and no shell** anywhere in the
package. Streams are compressed with the Spid3r `zlib_compress` builtin
(zlib format is exactly what PDF `/Filter /FlateDecode` expects), and the
whole file is assembled byte by byte in memory, then written with a single
`write_bytes` call — binary data never travels through strings.

---

## Quickstart (library)

```spid3r
import "spdf/lib" as pdf;

fn main() {
    let doc = pdf.pdf_new();

    let page = pdf.pdf_page_add(doc);           // A4 portrait, 595 x 842
    pdf.pdf_set_font(doc, "Helvetica", 12.0);
    pdf.pdf_text(doc, 72, 720, "Hello from Spid3r");
    pdf.pdf_fill_color(doc, 0.0, 0.0, 0.8);
    pdf.pdf_rect(doc, 72, 640, 200, 60, true);

    pdf.pdf_save(doc, "hello.pdf");
    return 0;
}
```

### The Result contract

Functions that can fail — every content operator, `pdf_bytes`, `pdf_save` —
return `ok(doc)` / `ok(bytes)` / `ok(path)` or `err("reason")`. Errors name
what is missing (no page yet, non-base-14 font, non-Latin-1 text) so callers
can react precisely. Pure helpers (`pdf_page_count`, `pdf_fmt_num`) return
plain values.

---

## API (facade: `import "spdf/lib" as pdf;`)

### Document

| Functions | Notes |
| --- | --- |
| `pdf_new` | empty document; defaults: Helvetica 12, FlateDecode on |
| `pdf_page_count` | number of pages added so far |

### Pages

| Functions | Notes |
| --- | --- |
| `pdf_page_add` | add an A4 portrait page (595 x 842 pt), returns the page map |
| `pdf_page_add_sized` | add a page of custom w x h in points (1 pt = 1/72 inch) |

Content operators always draw on the **last page added**.

### Text

| Functions | Notes |
| --- | --- |
| `pdf_set_font` | select a base-14 font and size for following text calls |
| `pdf_text` | draw a string at (x, y) in the current font: `BT /Fn size Tf x y Td (…) Tj ET` |

Fonts are registered in first-use order; their position defines the resource
keys `/F1`, `/F2`, … shared by page dictionaries and `Tf` operators. The 14
base-14 fonts are supported: Helvetica, Times and Courier families (regular,
bold, oblique, bold-oblique) plus Symbol and ZapfDingbats. Text must be
Latin-1 (WinAnsiEncoding); `(`, `)` and `\` are escaped automatically.

### Graphics

| Functions | Notes |
| --- | --- |
| `pdf_fill_color` | set fill color, RGB components 0..1 (`rg`) |
| `pdf_stroke_color` | set stroke color, RGB components 0..1 (`RG`) |
| `pdf_line` | draw a line from (x1, y1) to (x2, y2) (`m … l S`) |
| `pdf_rect` | rectangle at (x, y) sized w x h; filled with the fill color or stroked (`re f` / `re S`) |

### Output

| Functions | Notes |
| --- | --- |
| `pdf_bytes` | serialize the document into complete PDF file bytes (`ok(bytes)`) |
| `pdf_save` | serialize and write to a path in one shot (`ok(path)`) |
| `pdf_flate_compress`, `pdf_flate_decompress`, `pdf_flate_len` | zlib stream helpers with Latin-1 guarding |
| `pdf_is_fail`, `pdf_reason` | Result checks, netstack-style |

### Number formatting

`pdf_fmt_num` renders any coordinate or size canonically: rounded to 4
decimal places with trailing zeros trimmed, so `100.0` -> `"100"`,
`72.5` -> `"72.5"` and float artifacts never reach a PDF operator.

---

## HTML rendering (optional, v0.2.0)

`spdf` can render HTML to PDF the way `spatie/laravel-pdf` does: HTML in,
a real browser-rendered PDF out, backgrounds and landscape included.

**Requirements.** A Chromium-family browser — Chrome or Edge — installed on
the machine. Desktop targets only (Windows, macOS, Linux): this bridge
executes a process, so it is **not available under WASM/sandbox targets**.
Core PDF generation stays exactly as before — zero dependencies, no exec —
and the bridge only activates when you call it, degrading to an actionable
error when no browser is found.

Discovery order: the `SPID3R_PDF_BROWSER` environment variable (full binary
path) wins; then Chrome install locations, then Edge (ships with Windows).
Every candidate must survive a `--version` probe before it is used.

### Capability check

```spid3r
import "spdf/lib" as pdf;

fn main() {
    if pdf.pdf_html_available() {
        println("engine: " + pdf.pdf_reason(pdf.pdf_html_browser()));
    } else {
        println("no browser: install Chrome/Edge or set SPID3R_PDF_BROWSER");
    }
    return 0;
}
```

### Render (spatie parity)

```spid3r
let html = "<html><body><h1 style=\"background:#336699;color:white;padding:20px\">Invoice</h1><p>hello</p></body></html>";

pdf.pdf_html_save(html, "out.pdf");                     // like ->save($path)
let b = pdf.pdf_html_bytes(html);                       // like ->output() / bytes
pdf.pdf_html_save_opts(html, "land.pdf",
    map("landscape", true, "margin", "0"));
```

| Function | Notes |
| --- | --- |
| `pdf_html_available` | true when a usable Chrome/Edge/Chromium was found |
| `pdf_html_browser` | `ok("chrome")` / `ok("msedge")` / binary stem, or the actionable error |
| `pdf_html_save` / `pdf_html_save_opts` | render HTML to a PDF file (`ok(path)`) |
| `pdf_html_bytes` / `pdf_html_bytes_opts` | render HTML to PDF bytes (`ok(bytes)`) |

### Options (`*_opts`, all optional)

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `size` | string | `"A4"` | CSS page size: `"A4"`, `"Letter"`, `"Legal"`, `"A3"`, `"A5"` or custom like `"210mm 297mm"` |
| `landscape` | bool | `false` | appended to the size (`A4 landscape`) |
| `margin` | string | `"12mm"` | CSS page margin (`"0"` for edge-to-edge) |
| `background` | bool | `true` | force backgrounds to print; `false` drops the print-color-adjust rule |

Fragments without `<head>` are wrapped in a UTF-8 skeleton (charset utf-8,
page CSS injected); full documents keep their `<head>` and gain the
`<style>` block before `</head>`. Temp files use fixed names in the system
temp directory and are overwritten per call. Rendering execs the browser
binary directly (no shell), with a fallback flag order for older Chromium
builds that reject `--no-pdf-header-footer`.

---

## File layout produced by pdf_bytes

```
%PDF-1.7 + binary marker
1         << /Type /Catalog /Pages 2 0 R >>
2         << /Type /Pages /Kids [3 0 R …] /Count P >>
3..3+P-1  page objects (/MediaBox, /Resources, /Contents)
3+P..     FlateDecode content streams (one per page)
rest      base-14 font objects (/WinAnsiEncoding)
xref      classic table, every entry exactly 20 bytes
trailer + startxref + %%EOF
```

Set `doc["compress_streams"] = false` on the document map to emit plain,
uncompressed streams — handy for debugging generated operators.

---

## Roadmap

- **v0.3.0** — JPEG image embedding (`/DCTDecode`), image draw operators
- **v0.4.0** — reader-lite: parse page count, text extraction of simple files
- **v0.5.0** — font embedding (TTF subsets), /ToUnicode maps for full Unicode, PNG and CID support

## License

MIT — see `spider.toml`.

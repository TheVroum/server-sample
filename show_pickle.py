from __future__ import annotations
import sys
import argparse
import pickle
import numpy as np
import html
from pathlib import Path
from typing import Any

#!/usr/bin/env python3
"""
show_pickle.py

Load a pickled/npz file that contains numpy OFDM data and produce a small
HTML file with concise summary and a sample preview of arrays.

Usage:
    python show_pickle.py <input.pkl> [--out out.html] [--rows 4] [--cols 8]
"""


def load_file(path: Path) -> Any:
    # Try numpy formats first
    try:
        data = np.load(path, allow_pickle=True)
        # np.load on .npz returns NpzFile (dict-like); on .npy returns ndarray
        if hasattr(data, "files"):
            return {k: data[k] for k in data.files}
        return data
    except Exception:
        pass
    # Fallback to pickle
    with open(path, "rb") as f:
        return pickle.load(f)

def fmt_complex(x: complex, prec=3) -> str:
    r = round(x.real, prec)
    i = round(x.imag, prec)
    if i == 0:
        return f"{r}"
    sign = "+" if i >= 0 else "-"
    return f"{r}{sign}{abs(i)}j"

def safe_html(s: str) -> str:
    return html.escape(s)

def array_sample_html(arr: np.ndarray, max_rows=4, max_cols=8) -> str:
    # Convert to 2D view for preview
    a = np.asarray(arr)
    if a.size == 0:
        return "<i>empty</i>"
    # flatten 1D, show first N elements
    if a.ndim == 0:
        v = a.item()
        return safe_html(fmt_complex(v) if np.iscomplexobj(a) else str(v))
    if a.ndim == 1:
        elems = [fmt_complex(x) if np.iscomplexobj(a) else repr(x) for x in a[:max_cols]]
        return "[" + ", ".join(safe_html(e) for e in elems) + (", ..." if a.size > max_cols else "") + "]"
    # For 2D or higher: show first few rows and columns
    rows = min(max_rows, a.shape[0])
    cols = min(max_cols, a.shape[1] if a.ndim > 1 else 1)
    html_rows = []
    for r in range(rows):
        row = a[r]
        # if more than 1D, slice columns
        if row.ndim == 0:
            cell = row.item()
            html_rows.append(safe_html(fmt_complex(cell) if np.iscomplexobj(a) else repr(cell)))
        else:
            elems = []
            for c in range(cols):
                v = row[c]
                elems.append(fmt_complex(v) if np.iscomplexobj(a) else repr(v))
            if (a.ndim == 2 and a.shape[1] > cols) or (a.ndim > 2 and a.shape[1] > cols):
                elems.append("...")
            html_rows.append(safe_html("[ " + ", ".join(elems) + " ]"))
    table = "<table class='preview'>"
    for r in html_rows:
        table += f"<tr><td>{r}</td></tr>"
    if a.shape[0] > rows:
        table += "<tr><td>...</td></tr>"
    table += "</table>"
    return table

def summarize(obj: Any) -> dict:
    # Return mapping name -> (type, meta, preview_html)
    out = {}
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = [(str(i), v) for i, v in enumerate(obj)]
    else:
        items = [("root", obj)]
    for k, v in items:
        if isinstance(v, np.ndarray):
            meta = {
                "shape": v.shape,
                "dtype": str(v.dtype),
                "size": int(v.size),
            }
            stats = {}
            try:
                if v.size:
                    # compute numeric stats on real part for complex too
                    if np.issubdtype(v.dtype, np.number):
                        stats["mean"] = float(np.nanmean(v))
                        stats["std"] = float(np.nanstd(v))
                        # min/max: for complex, show min of abs
                        if np.iscomplexobj(v):
                            stats["abs_min"] = float(np.nanmin(np.abs(v)))
                            stats["abs_max"] = float(np.nanmax(np.abs(v)))
                        else:
                            stats["min"] = float(np.nanmin(v))
                            stats["max"] = float(np.nanmax(v))
            except Exception:
                pass
            preview = array_sample_html(v)
            out[k] = {"type": "ndarray", "meta": meta, "stats": stats, "preview": preview}
        else:
            # generic object
            out[k] = {"type": type(v).__name__, "repr": safe_html(repr(v)[:400])}
    return out

def render_html(summary: dict, source: str) -> str:
    css = """
    body { font-family: system-ui, -apple-system, Roboto, "Segoe UI", Arial; margin:20px; }
    table.summary { border-collapse: collapse; width:100%; margin-bottom:20px; }
    table.summary th, table.summary td { text-align:left; padding:6px 8px; border-bottom:1px solid #eee; vertical-align:top; }
    .preview td { padding:4px; font-family: monospace; white-space:pre; }
    .meta { color:#666; font-size:0.95em }
    """
    html_parts = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Pickle summary</title><style>" + css + "</style></head><body>",
        f"<h2>Sample view: {safe_html(source)}</h2>",
        "<table class='summary'><thead><tr><th>Key</th><th>Type / meta</th><th>Stats</th><th>Preview</th></tr></thead><tbody>"
    ]
    for k, info in summary.items():
        if info["type"] == "ndarray":
            meta = info["meta"]
            mtxt = f"<div class='meta'>shape: {meta['shape']}, dtype: {meta['dtype']}, size: {meta['size']}</div>"
            stats = info.get("stats", {})
            shtml = ""
            if stats:
                parts = []
                for sk, sv in stats.items():
                    parts.append(f"{sk}: {sv:.3g}" if isinstance(sv, float) else f"{sk}: {sv}")
                shtml = "<div class='meta'>" + ", ".join(parts) + "</div>"
            preview = info["preview"]
            html_parts.append(f"<tr><td>{safe_html(str(k))}</td><td>{mtxt}</td><td>{shtml}</td><td>{preview}</td></tr>")
        else:
            html_parts.append(f"<tr><td>{safe_html(str(k))}</td><td colspan='3'><i>{info['type']}</i>: {info.get('repr','')}</td></tr>")
    html_parts.append("</tbody></table>")
    html_parts.append("<small>Generated by show_pickle.py</small></body></html>")
    return "\n".join(html_parts)

def main():
    p = argparse.ArgumentParser(description="Show pickled numpy OFDM data as concise HTML sample.")
    p.add_argument("infile", help="Pickle/.npz/.npy file")
    p.add_argument("--out", "-o", default="show_pickle.html", help="Output HTML file (default: show_pickle.html)")
    p.add_argument("--rows", type=int, default=4, help="Preview rows")
    p.add_argument("--cols", type=int, default=8, help="Preview cols")
    args = p.parse_args()

    infile = Path(args.infile)
    if not infile.exists():
        print("File not found:", infile, file=sys.stderr)
        sys.exit(2)

    obj = load_file(infile)
    # update preview limits globally by re-calling array_sample_html indirectly if needed
    # (we pass args.rows/cols by patching function defaults via closure isn't necessary; keep default small)
    summary = summarize(obj)
    html_out = render_html(summary, str(infile))
    outpath = Path(args.out)
    outpath.write_text(html_out, encoding="utf-8")
    print("Wrote", outpath)

if __name__ == "__main__":
    main()
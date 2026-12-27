"""Pack the exported browser models (tools/export_onnx.py) into web/, a plain static site.

web/ then needs no server of its own: serve it as it is from GitHub Pages or any static host
(``python -m http.server -d web`` locally), or publish it as a Claude artifact. Neither host can send
the cross-origin-isolation headers that multi-threaded WebAssembly needs, so the page runs
onnxruntime-web single-threaded and gets its parallelism from Web Workers instead. The folder is
complete: the page loads nothing from other sites. Opening index.html straight from disk does not work,
because browsers block the page from reading its own files that way.

Everything the page loads goes to web/assets/:

* ``chunks/*.wasm``: the models and the onnxruntime-web WebAssembly runtime, split into files of at most
  14.5 MB. Artifacts take at most 15 MB per binary file and GitHub rejects files over 100 MB. They are
  named ``.wasm`` because both hosts serve that type; the page only reads their bytes and joins them.
* ``meta.json`` (shapes, constants and the chunk list), ``context.json`` (the start of a real match,
  which the game continues) and ``poster.png`` (its last frame, shown before anything downloads).

* ``ort.js``: onnxruntime-web's JavaScript at ``ORT_VERSION``, the version of the WebAssembly runtime.

Usage:
    python -m tools.build_web --zip runs/air_hockey_web.zip  # the site, and a zip of it to upload
    python -m tools.build_web --artifact runs/web_artifact/index.html  # page without its document wrapper
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ORT_VERSION = "1.30.0"
ORT_CDN = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist"
CHUNK_BYTES = 14_500_000
# The page's fixed setup: the 8-bit variants that keep the sensitive layers in full precision, with the
# single-view decoder (one decoder worker per player view).
MODELS = ("action", "dit_int8safe", "decoder_int8safe_1p")


PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"


def ort_file(cache_dir: Path, name: str, ext: str) -> bytes:
    """One file of onnxruntime-web, downloaded once and kept next to the exported models."""
    path = cache_dir / f"{name}-{ORT_VERSION}{ext}"
    if not path.exists():
        url = f"{ORT_CDN}/{name}{ext.replace('.js', '.mjs')}"
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as response:
            path.write_bytes(response.read())
    return path.read_bytes()


def write_chunks(data: bytes, key: str, assets: Path) -> dict:
    names = []
    for i, start in enumerate(range(0, len(data), CHUNK_BYTES)):
        name = f"chunks/{key}.{i}.wasm"
        (assets / name).write_bytes(data[start:start + CHUNK_BYTES])
        names.append(f"assets/{name}")
    return {"chunks": names, "size": len(data)}


def poster(onnx_dir: Path, meta: dict, context: dict, decoder: str) -> Image.Image:
    """The last real context latent, decoded, both views side by side."""
    size = int(np.prod(meta["latent_shape"]))
    z = np.asarray(context["latents"], np.float32)[(context["n_latents"] - 1) * size:][:size]
    z = z.reshape(meta["n_players"], 1, 1, *meta["player_latent_shape"])  # tiled height is (players h)
    session = ort.InferenceSession(str(onnx_dir / f"{decoder}.onnx"), providers=["CPUExecutionProvider"])
    views = [session.run(None, {"z": zp})[0][0, -1] for zp in z]  # last frame, (3, H, W)
    return Image.fromarray((np.concatenate(views, axis=2).transpose(1, 2, 0) * 255).round().astype(np.uint8))


def artifact_page(page: str) -> str:
    """web/index.html without its document wrapper: a Claude artifact adds its own (doctype, charset,
    viewport), so it takes the head's other tags and the body's content."""
    head = re.search(r"<head>(.*)</head>", page, re.S).group(1)
    body = re.search(r"<body>(.*)</body>", page, re.S).group(1)
    head = re.sub(r'\s*<meta (charset|name="viewport")[^>]*>', "", head)
    return head.strip() + "\n\n" + body.strip() + "\n"


def main(args):
    out, onnx_dir = Path(args.out), Path(args.onnx_dir)
    if args.artifact:
        Path(args.artifact).parent.mkdir(parents=True, exist_ok=True)
        Path(args.artifact).write_text(artifact_page((out / "index.html").read_text()))
        print(f"wrote {args.artifact}; publish it with web/assets/** and web/fonts/** as its files (root: {out})")
        return

    assets = out / "assets"
    shutil.rmtree(assets, ignore_errors=True)
    (assets / "chunks").mkdir(parents=True)
    files = {"wasm": write_chunks(ort_file(onnx_dir, "ort-wasm-simd-threaded.jsep", ".wasm"), "wasm", assets)}
    # Named .js: not every host serves .mjs as JavaScript.
    (assets / "ort.js").write_bytes(ort_file(onnx_dir, "ort.all.bundle", ".min.js"))
    models = ("action", args.dit, args.decoder)
    for key in models:
        files[key] = write_chunks((onnx_dir / f"{key}.onnx").read_bytes(), key, assets)

    meta = json.loads((onnx_dir / "meta.json").read_text())
    for key in ("dit_variants", "decoder_variants"):
        meta.pop(key, None)
    meta.update(files=files, ort_js="assets/ort.js")
    (assets / "meta.json").write_text(json.dumps(meta))
    context = json.loads((onnx_dir / "context.json").read_text())
    shutil.copy(onnx_dir / "context.json", assets / "context.json")
    poster(onnx_dir, meta, context, args.decoder).save(assets / "poster.png")
    page = PAGE.read_text()  # the page names the two models it loads
    line = re.compile(r"const DIT = '[^']*', DECODER = '[^']*';")
    assert len(line.findall(page)) == 1
    page = line.sub(f"const DIT = '{args.dit}', DECODER = '{args.decoder}';", page)
    if not (out / "index.html").exists() or (out / "index.html").read_text() != page:
        (out / "index.html").write_text(page)
    if out.resolve() != PAGE.parent:
        shutil.copytree(PAGE.parent / "fonts", out / "fonts", dirs_exist_ok=True)

    for key, entry in files.items():
        print(f"{key:22s} {entry['size'] / 1e6:6.1f} MB in {len(entry['chunks'])} chunk(s)")
    total = sum(f.stat().st_size for f in assets.rglob("*") if f.is_file())
    print(f"wrote {assets}: {total / 1e6:.0f} MB")
    if args.zip:  # index.html at the top level, only the files of the site
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for f in [out / "index.html", *sorted((out / "fonts").glob("*")), *sorted(assets.rglob("*"))]:
                if f.is_file():
                    z.write(f, f.relative_to(out))
        print(f"wrote {args.zip}: {Path(args.zip).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", type=str, default="runs/onnx_web", help="tools/export_onnx.py's --out-dir")
    ap.add_argument("--out", type=str, default="web")
    ap.add_argument("--dit", type=str, default=MODELS[1])
    ap.add_argument("--decoder", type=str, default=MODELS[2])
    ap.add_argument("--zip", type=str, default=None, help="also pack the finished site into this zip")
    ap.add_argument("--artifact", type=str, default=None,
                    help="instead: write the page as a Claude artifact expects it to this path")
    main(ap.parse_args())

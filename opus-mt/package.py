"""Opus-MT-käännösmallit Sävyä varten: yksi zip-paketti kutakin käännössuuntaa kohti.

Lähde: Helsingin yliopiston Opus-MT-mallit (Helsinki-NLP), ONNX- ja int8-muunnokset Hugging Facesta
(Xenova, onnx-community). Paketissa on vain se, mitä puhelin tarvitsee:

    encoder.onnx   kooderi (int8)
    decoder.onnx   yhdistetty dekooderi välimuistilla (int8)
    source.spm     lähdekielen SentencePiece-malli
    vocab.txt      yhteinen sanasto, yksi palanen riviä kohti (rivinumero = tunniste)
    model.txt      source, target, targetToken, upstream, onnx, license
    README.txt     alkuperä ja lisenssi
    LICENSE-Apache-2.0.txt   lisenssin teksti (Apache 2.0 -mallit; CC BY 4.0 -mallissa linkki README:ssä)

Käyttö (lataukset omissa kansioissaan, ks. DIRECTIONS):
    python -I tools/opusmt/package.py <latauskansio> <tuloskansio> [suunta ...]

Tulos: <tuloskansio>/<src>-<tgt>/ (purettuna, testejä varten) ja <tuloskansio>/opus-mt-<src>-<tgt>-int8.zip
sekä SHA-256 ja koko. Mallitiedostoja ei ajeta eikä niistä ladata koodia.
"""
import hashlib
import json
import os
import shutil
import sys
import zipfile

# (lähde, kohde, latauskansio, alkuperäinen malli, kohdekielen merkki, lisenssi)
DIRECTIONS = [
    ("fi", "en", "opus-mt-fi-en", "Helsinki-NLP/opus-mt-fi-en", None, "Apache-2.0"),
    ("en", "fi", "opus-mt-en-fi", "Helsinki-NLP/opus-mt-en-fi", None, "Apache-2.0"),
    ("fr", "en", "opus-mt-fr-en", "Helsinki-NLP/opus-mt-fr-en", None, "Apache-2.0"),
    ("en", "fr", "opus-mt-en-fr", "Helsinki-NLP/opus-mt-en-fr", None, "Apache-2.0"),
    ("sv", "en", "opus-mt-sv-en", "Helsinki-NLP/opus-mt-sv-en", None, "Apache-2.0"),
    ("en", "sv", "opus-mt-en-sv", "Helsinki-NLP/opus-mt-en-sv", None, "Apache-2.0"),
    ("de", "en", "opus-mt-de-en", "Helsinki-NLP/opus-mt-de-en", None, "Apache-2.0"),
    ("en", "de", "opus-mt-en-de", "Helsinki-NLP/opus-mt-en-de", None, "CC-BY-4.0"),
    ("es", "en", "opus-mt-es-en", "Helsinki-NLP/opus-mt-es-en", None, "Apache-2.0"),
    ("en", "es", "opus-mt-en-es", "Helsinki-NLP/opus-mt-en-es", None, "Apache-2.0"),
    ("it", "en", "opus-mt-it-en", "Helsinki-NLP/opus-mt-it-en", None, "Apache-2.0"),
    ("en", "it", "opus-mt-en-it", "Helsinki-NLP/opus-mt-en-it", None, "Apache-2.0"),
    ("pt", "en", "opus-mt-ROMANCE-en", "Helsinki-NLP/opus-mt-ROMANCE-en", None, "Apache-2.0"),
    # >>pt_PT<< tuotti sekakieltä (katalaania ja espanjaa), >>pt<< oikeaa portugalia.
    ("en", "pt", "opus-mt-en-ROMANCE", "Helsinki-NLP/opus-mt-en-ROMANCE", ">>pt<<", "Apache-2.0"),
    ("tr", "en", "opus-mt-tr-en", "Helsinki-NLP/opus-mt-tr-en", None, "Apache-2.0"),
    ("en", "tr", "opus-mt-en-trk-ONNX", "Helsinki-NLP/opus-mt-en-trk", ">>tur<<", "Apache-2.0"),
    ("ar", "en", "opus-mt-ar-en", "Helsinki-NLP/opus-mt-ar-en", None, "Apache-2.0"),
    ("en", "ar", "opus-mt-en-ar", "Helsinki-NLP/opus-mt-en-ar", ">>ara<<", "Apache-2.0"),
]

README = """Opus-MT {src} -> {tgt} for the Sävy app (on-device translation)

Original model: {upstream} (https://huggingface.co/{upstream})
  J. Tiedemann and S. Thottingal (2020): OPUS-MT - Building open translation services for the World.
  Proceedings of the 22nd Annual Conference of the European Association for Machine Translation (EAMT).
ONNX/int8 conversion: {onnx}
License: {license} (same as the original model){license_note}. The files are unmodified except that
vocab.json was rewritten as vocab.txt (one piece per line, line number = id).
"""

LICENSE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "LICENSE-Apache-2.0.txt")
LICENSE_NOTES = {
    "Apache-2.0": ", see LICENSE-Apache-2.0.txt",
    "CC-BY-4.0": ", https://creativecommons.org/licenses/by/4.0/",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def vocab_txt(vocab_json):
    with open(vocab_json, encoding="utf-8") as f:
        vocab = json.load(f)
    if not isinstance(vocab, dict):
        raise SystemExit("vocab.json ei ole objekti")
    by_id = sorted(vocab.items(), key=lambda kv: kv[1])
    for i, (piece, idx) in enumerate(by_id):
        if idx != i:
            raise SystemExit(f"sanaston tunnisteet eivät ole yhtenäiset kohdassa {i}")
        if not isinstance(piece, str) or "\n" in piece or "\r" in piece:
            raise SystemExit(f"palasta {idx} ei voi tallentaa riville")
    return "\n".join(p for p, _ in by_id) + "\n", vocab


def build(dl, out, d):
    src, tgt, folder, upstream, token, license_ = d
    base = os.path.join(dl, folder)
    with open(os.path.join(base, "SOURCE"), encoding="utf-8") as f:
        onnx_source = f.read().strip()
    text, vocab = vocab_txt(os.path.join(base, "vocab.json"))
    for special in ("</s>", "<unk>", "<pad>"):
        if special not in vocab:
            raise SystemExit(f"{folder}: sanastosta puuttuu {special}")
    if token is not None and token not in vocab:
        raise SystemExit(f"{folder}: sanastosta puuttuu kohdekielen merkki {token}")
    with open(os.path.join(base, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    if config.get("decoder_start_token_id") != vocab["<pad>"] or config.get("eos_token_id") != vocab["</s>"]:
        raise SystemExit(f"{folder}: aloitus- tai lopetusmerkki poikkeaa odotetusta")

    target = os.path.join(out, f"{src}-{tgt}")
    shutil.rmtree(target, ignore_errors=True)
    os.makedirs(target)
    shutil.copyfile(os.path.join(base, "onnx", "encoder_model_quantized.onnx"), os.path.join(target, "encoder.onnx"))
    shutil.copyfile(os.path.join(base, "onnx", "decoder_model_merged_quantized.onnx"), os.path.join(target, "decoder.onnx"))
    shutil.copyfile(os.path.join(base, "source.spm"), os.path.join(target, "source.spm"))
    with open(os.path.join(target, "vocab.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    meta = {
        "source": src, "target": tgt, "targetToken": token or "",
        "upstream": upstream, "onnx": onnx_source, "license": license_,
    }
    with open(os.path.join(target, "model.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"{k}={v}\n" for k, v in meta.items()))
    with open(os.path.join(target, "README.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(README.format(src=src, tgt=tgt, upstream=upstream, onnx=onnx_source, license=license_,
                              license_note=LICENSE_NOTES[license_]))
    names = ["model.txt", "README.txt", "vocab.txt", "source.spm", "encoder.onnx", "decoder.onnx"]
    if license_ == "Apache-2.0":
        shutil.copyfile(LICENSE_FILE, os.path.join(target, "LICENSE-Apache-2.0.txt"))
        names.insert(2, "LICENSE-Apache-2.0.txt")

    zip_path = os.path.join(out, f"opus-mt-{src}-{tgt}-int8.zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        for name in names:
            # ONNX-tiedostot tallennetaan pakkaamatta (int8 ei juuri pakkaudu, purku on nopeampi).
            method = zipfile.ZIP_STORED if name.endswith(".onnx") else zipfile.ZIP_DEFLATED
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 11, 0, 0, 0))
            info.compress_type = method
            info.external_attr = 0o644 << 16
            with open(os.path.join(target, name), "rb") as f:
                z.writestr(info, f.read())
    size = os.path.getsize(zip_path)
    print(f"{src}-{tgt}\t{size}\t{sha256(zip_path)}\t{token or '-'}")


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    dl, out = sys.argv[1], sys.argv[2]
    wanted = set(sys.argv[3:])
    os.makedirs(out, exist_ok=True)
    for d in DIRECTIONS:
        if not wanted or f"{d[0]}-{d[1]}" in wanted:
            build(dl, out, d)


if __name__ == "__main__":
    main()

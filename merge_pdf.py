# -*- coding: utf-8 -*-
"""Append the normalized PDF corpus into the main normalized dataset."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import normalize as N  # noqa: E402

MAIN = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized")
PDF = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized_pdf")


def main():
    writer = N.ShardWriter(MAIN)
    added = {"train": 0, "valid": 0, "test": 0}
    for split in ("train", "valid", "test"):
        for f in sorted((PDF / split).glob("shard_*.jsonl")):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    writer.write(split, json.dumps({"text": rec["text"]},
                                                   ensure_ascii=False) + "\n")
                    added[split] += 1
    writer.close()

    # update manifest
    manifest_path = MAIN / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pdf_manifest = json.loads((PDF / "manifest.json").read_text(encoding="utf-8"))
    manifest["sources"]["pdf"] = pdf_manifest["sources"]["pdf"]
    manifest["sources"]["pdf"]["note"] = (
        "text-layer extraction + Tesseract OCR; merged from normalized_pdf/")
    manifest["outputs"] = {}
    for split in ("train", "valid", "test"):
        files = sorted((MAIN / split).glob("shard_*.jsonl"))
        manifest["outputs"][split] = {
            "shards": len(files),
            "bytes": sum(f.stat().st_size for f in files),
        }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print("added:", added)
    print("outputs:", json.dumps(manifest["outputs"], indent=1))


if __name__ == "__main__":
    main()

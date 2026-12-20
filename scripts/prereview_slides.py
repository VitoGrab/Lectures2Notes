"""Conservative, all-pairs slide duplicate proposals; never delete frames."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

import numpy as np
from PIL import Image

from lecture_export import (AUTO_DISCARD, file_at, read_json, read_review,
                            verify_unified, is_unified, slide_files, write_review)

VERSION = "auto-v1"


def words(ocr):
    text = unicodedata.normalize("NFKC", ocr.get("quick_text") or "").casefold()
    return Counter(re.findall(r"[^\W_]+(?:[.,]\d+)?", text, flags=re.UNICODE))


def reliable(ocr, tokens):
    return (ocr.get("parse_valid", False) and
            (ocr.get("model_confidence") or 0) >= .45 and
            sum(tokens.values()) >= 5 and sum(len(k)*v for k,v in tokens.items()) >= 22)


def feature(path, row):
    with Image.open(path) as im:
        ratio = im.width / im.height
        rgb = np.asarray(im.convert("RGB").resize((192, 144), Image.Resampling.LANCZOS),
                         dtype=np.uint8)
    ocr = row.get("ocr", {})
    tokens = words(ocr)
    numeric = ({w for w in tokens if any(c.isdigit() for c in w)}
               if ocr.get("parse_valid") and (ocr.get("model_confidence") or 0) >= .65 else set())
    return ratio, rgb.astype(np.int16), tokens, reliable(ocr, tokens), numeric


def pair(early, late):
    """Return match type or None. Later text must not lose readable evidence."""
    ar, a, aw, aok, digits_a = early
    br, b, bw, bok, digits_b = late
    if abs(ar/br-1) > .035:
        return None
    diff = np.abs(a-b).max(axis=2)
    mean = float(diff.mean()) / 255
    fraction = float((diff > 25).mean())
    tiles = diff.reshape(12, 12, 16, 12).mean(axis=(1,3)) / 255
    peak = float(tiles.max())
    # Visible reliable text changes veto even near-identical slides. For
    # low/absent OCR require stricter visual evidence, not matching blank OCR.
    if aok and bok and aw - bw:
        return None
    # Numeric differences should not be hidden by a nearly identical layout.
    if digits_a and digits_b and not digits_a <= digits_b:
        return None
    if (mean <= .006 and fraction <= .009 and peak <= .045
            or mean <= .012 and fraction <= .003 and peak <= .045):
        return "visual"
    if not (aok and bok):
        return None
    if aw == bw and mean <= .013 and fraction <= .025 and peak <= .09:
        return "text+visual"
    # Progressive text reveal: require containment, extra words, and no
    # substantial colored change (important for clinical photographs).
    if aw != bw and not (aw - bw):
        colored = ((a.max(axis=2)-a.min(axis=2)>28) |
                   (b.max(axis=2)-b.min(axis=2)>28))
        if (mean <= .026 and fraction <= .065 and peak <= .22
                and float(((diff > 25) & colored).mean()) <= .002):
            return "text-reveal"
    return None


def proposals(root, roi_mode):
    root = root.resolve(strict=True)
    if roi_mode == "zoom":
        if not is_unified(root):
            raise ValueError("Finalize the local slide layout before pre-review")
        names, candidates, _ = verify_unified(root)
    else:
        _, candidates = slide_files(root, "off")
        names = candidates
    timeline = read_json(root, "slides/timestamps.json")
    raw = read_json(root, "slides_raw.json")
    if [r["filename"] for r in timeline] != names or [r["filename"] for r in raw] != names:
        raise ValueError("Slide timeline/OCR mismatch")
    # Existing extractor preserves occurrence order, including returns.
    candidate_set = set(candidates)
    rows = {r["filename"]: r for r in raw}
    order = [n for n in names if n in candidate_set]
    feats = [feature(file_at(root, "slides/"+n), rows[n]) for n in order]
    matches = {}
    for i in range(len(order)):
        for j in range(i+1, len(order)):
            match = pair(feats[i], feats[j])
            if match:
                matches[i,j] = match
    # Reverse chronological complete-link grouping prevents a transitive
    # A~B~C chain from collapsing genuinely different A and C.
    groups = []
    for i in range(len(order)-1, -1, -1):
        for group in groups:
            if all((i,j) in matches for j in group):
                group.append(i)
                break
        else:
            groups.append([i])
    result = {n: ("discard", AUTO_DISCARD) for n in names if n not in candidate_set}
    for group in groups:
        last = group[0]
        rep = order[last]
        result[rep] = ("keep", f"{VERSION}: last of {len(group)} occurrence(s)")
        for i in group[1:]:
            result[order[i]] = ("duplicate", f"{VERSION}: {rep}; {matches[i,last]}")
    return [(n, *result[n]) for n in names]


def run(root, roi_mode, apply):
    rows = proposals(root, roi_mode)
    slides = root / "slides"
    dest = slides / ("review.tsv" if apply else "review.auto.tsv")
    if apply:
        existing = read_review(dest)
        if set(existing) != {r[0] for r in rows}:
            raise ValueError("Existing review rows do not match timeline")
        # Update untouched generated pending rows only. Preserve all explicit
        # decisions, including default discards for missing crops.
        rows = [(n, s, c) if existing[n] == ("pending", "") else
                (n, *existing[n]) for n,s,c in rows]
    fd, name = tempfile.mkstemp(prefix=".prereview-", dir=slides)
    os.close(fd)
    tmp = Path(name)
    try:
        write_review(tmp, rows)
        if apply:
            os.replace(tmp, dest)
        elif dest.exists():
            if dest.is_symlink() or dest.read_bytes() != tmp.read_bytes():
                raise ValueError("review.auto.tsv already exists with different content; move it aside")
        else:
            os.link(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    counts = Counter(s for _,s,_ in rows)
    print(f"[prereview] {len(rows)} rows: {dict(counts)} -> {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--roi-mode", default="zoom", choices=("zoom", "off"))
    parser.add_argument("--apply", action="store_true", help="Update only untouched pending rows in review.tsv")
    args = parser.parse_args()
    try:
        run(args.out_dir.resolve(strict=True), args.roi_mode, args.apply)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

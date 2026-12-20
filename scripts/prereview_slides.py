"""Conservative, all-pairs slide duplicate proposals; never delete frames."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

import numpy as np
from PIL import Image, ImageDraw

from slide_registration import aligned_similarity, registration_feature

from lecture_export import (AUTO_DISCARD, file_at, read_json, read_review,
                            verify_unified, is_unified, slide_files, write_review)

VERSION = "auto-v3"
SUGGESTION_MINIMUM = 75.0
SUGGESTION_LIMIT = 3
# Only a small lower strip may contain player controls. Never exclude it
# from the whole-frame checks (slides may also contain real content there).
BODY_ROWS = 132
DETAIL_BODY_ROWS = 264
ALT_NAME = re.compile(r"review\.auto(?:-[A-Za-z0-9_-]+)?\.tsv")
NUMERIC_CONTEXT = re.compile(
    r"(?<![\w.,])(?P<value>\d+(?:[.,]\d+)?)\s*(?P<unit>%|mg|µg|μg|mcg|g|kg|ml|mm|cm|mmol|mol|iu|j\.m\.)(?!\w)",
    re.IGNORECASE,
)


def words(ocr):
    text = unicodedata.normalize("NFKC", ocr.get("quick_text") or "").casefold()
    return Counter(re.findall(r"[^\W_]+(?:[.,]\d+)?", text, flags=re.UNICODE))


def reliable(ocr, tokens):
    return (ocr.get("parse_valid", False) and
            (ocr.get("model_confidence") or 0) >= .45 and
            sum(tokens.values()) >= 5 and sum(len(k)*v for k,v in tokens.items()) >= 22)


@dataclass(frozen=True)
class SlideFeature:
    ratio: float
    rgb: np.ndarray
    detail: np.ndarray
    tokens: Counter
    reliable: bool
    numbers: set
    numeric_context: frozenset
    path: Path


@dataclass(frozen=True)
class Comparison:
    match: str | None
    similarity: float


def feature(path, row):
    with Image.open(path) as im:
        ratio = im.width / im.height
        image = im.convert("RGB")
        rgb = np.asarray(image.resize((192, 144), Image.Resampling.LANCZOS),
                         dtype=np.int16)
        detail = np.asarray(image.resize((384, 288), Image.Resampling.LANCZOS),
                            dtype=np.int16)
    ocr = row.get("ocr", {})
    tokens = words(ocr)
    valid = ocr.get("parse_valid") and (ocr.get("model_confidence") or 0) >= .65
    numbers = {w for w in tokens if any(c.isdigit() for c in w)} if valid else set()
    # Inline quantities are far more trustworthy than isolated OCR digits
    # from a mouse pointer, photograph, or player buttons.
    numeric_context = frozenset(
        (m["value"].replace(",", "."), m["unit"].casefold())
        for m in NUMERIC_CONTEXT.finditer(unicodedata.normalize("NFKC", ocr.get("quick_text") or ""))
    ) if valid else frozenset()
    return SlideFeature(ratio, rgb, detail, tokens, reliable(ocr, tokens), numbers, numeric_context, Path(path))


def quantity_conflict(a, b):
    for unit in {u for _, u in a.numeric_context} & {u for _, u in b.numeric_context}:
        av = {v for v,u in a.numeric_context if u == unit}
        bv = {v for v,u in b.numeric_context if u == unit}
        if av - bv and bv - av:
            return True
    return False



def moved_pointer(early, late):
    """Recognize two tiny, relocated white arrow shapes at native resolution.

    This is deliberately narrower than a general local-change tolerance:
    clinical features or text changes must not be masked as cursor motion.
    """
    with Image.open(early.path) as first, Image.open(late.path) as second:
        w, h = first.size
        if first.size != second.size or w * h > 16_000_000:
            return False
        a = np.asarray(first.convert("RGB"), dtype=np.int16)
        b = np.asarray(second.convert("RGB"), dtype=np.int16)
    diff = np.abs(a-b).max(axis=2)
    ref = Image.new("L", (24, 24))
    ImageDraw.Draw(ref).polygon(
        [(0,0),(0,18),(6,13),(12,23),(17,20),(11,12),(23,12)], fill=255)
    reference = np.asarray(ref) > 0

    def iou(x, y):
        return float((x & y).sum()) / max(1, int((x | y).sum()))

    shapes = []
    boxes = []
    for x, y in ((a,b), (b,a)):
        mask = ((x.min(axis=2) >= 205) &
                (x.max(axis=2)-x.min(axis=2) <= 65) &
                ((x-y).mean(axis=2) > 40) & (diff > 60))
        yy, xx = np.where(mask)
        if not 6 <= len(xx) <= min(400, .0002*w*h):
            return False
        l,t,r,bot = int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
        bw,bh = r-l,bot-t
        if not (3 <= bw <= max(6, round(.018*w)) and
                4 <= bh <= max(8, round(.026*h)) and .35 <= bw/bh <= 1.1):
            return False
        shape = np.asarray(Image.fromarray(mask[t:bot,l:r].astype(np.uint8)*255)
                           .resize((24,24), Image.Resampling.NEAREST)) > 0
        # The arrow has a pointed top-left, flared middle and narrow tail.
        top_left = int(shape[:6,:12].sum())
        top_right = int(shape[:6,12:].sum())
        if not (.20 <= shape.mean() <= .65 and top_left >= 6 and
                top_right <= .15*top_left and shape[-6:].mean() <= .45 and
                iou(shape,reference) >= .53):
            return False
        shapes.append(shape)
        pad = max(3,round(.004*h))
        boxes.append((max(0,l-pad),max(0,t-pad),min(w,r+pad),min(h,bot+pad)))
    if iou(*shapes) < .53:
        return False
    l,t,r,bot = boxes[0]
    l2,t2,r2,bot2 = boxes[1]
    if l < r2 and l2 < r and t < bot2 and t2 < bot:
        return False
    allowed = np.zeros(diff.shape,dtype=bool)
    for l,t,r,bot in boxes:
        allowed[t:bot,l:r] = True
    # Allow mild codec ringing, not another changed feature elsewhere.
    return (np.count_nonzero((diff > 60) & ~allowed) == 0 and
            np.count_nonzero((diff > 40) & ~allowed) <= 2 and
            np.count_nonzero((diff > 25) & ~allowed) <= .00015*w*h)

def compare(early, late):
    """Match type and percentage of low-resolution pixels within RGB tolerance."""
    if abs(early.ratio/late.ratio-1) > .035:
        return Comparison(None, 0.0)
    a, b = early.rgb, late.rgb
    aw, bw = early.tokens, late.tokens
    aok, bok = early.reliable, late.reliable
    diff = np.abs(a-b).max(axis=2)
    mean = float(diff.mean()) / 255
    fraction = float((diff > 25).mean())
    tiles = diff.reshape(12, 12, 16, 12).mean(axis=(1,3)) / 255
    peak = float(tiles.max())
    similarity = 100 * (1 - fraction)

    def result(match=None):
        return Comparison(match, similarity)

    # Even almost identical slides may differ in a medically important dose
    # or percentage. Explicit contradictory quantities block merging.
    if quantity_conflict(early, late):
        return result()

    # Near-identical frames: allow mild whole-frame brightness variation,
    # noisy OCR, small cursor changes and bottom player controls. The low
    # resolution test alone is not enough: inspect the body at double the
    # resolution to avoid hiding changed text and small clinical features.
    body = diff[:BODY_ROWS]
    if (mean <= .012 and fraction <= .004 and
            float((body > 25).mean()) <= .001 and
            float(tiles[:-1].max()) <= .045 and
            float(tiles[-1,4:12].max()) <= .045):
        hd = np.abs(early.detail-late.detail).max(axis=2)
        hd_body = hd[:DETAIL_BODY_ROWS]
        hd_tiles = hd_body.reshape(22, 12, 32, 12).mean(axis=(1,3)) / 255
        footer_tiles = hd[DETAIL_BODY_ROWS:].reshape(2, 12, 32, 12).mean(axis=(1,3)) / 255
        # The central footer is treated as content; corner controls have
        # bounded tolerance rather than a blanket ignore mask.
        if float(footer_tiles[:,8:24].max()) > .045:
            return result()
        strong = float((hd_body > 25).mean())
        hd_peak = float(hd_tiles.max())
        # A tiny, isolated changed tile may be a cursor. In that case demand
        # matching meaningful OCR words (not stray one-character tokens).
        meaningful_a = {w for w in aw if len(w) >= 3 and w.isalpha()}
        meaningful_b = {w for w in bw if len(w) >= 3 and w.isalpha()}
        cursor = (bool(meaningful_a) and meaningful_a == meaningful_b
                  and strong <= .0004 and hd_peak <= .09
                  and np.count_nonzero(hd_tiles > .045) <= 1)
        # A subpixel crop/scale change can produce many tiny edge
        # differences across a photograph. Require dispersed changes,
        # not a concentrated local detail, and a near-exact coarse image.
        changed_tiles = (hd_body > 25).reshape(22, 12, 32, 12).sum(axis=(1,3))
        changed_count = int(changed_tiles.sum())
        resampled = (0 < strong <= .005 and hd_peak <= .055
                     and float((body > 25).mean()) <= .0003
                     and np.count_nonzero(changed_tiles) >= 12
                     and int(changed_tiles.max()) <= .1 * changed_count)
        pointer = (not cursor and not resampled and
                   .00015 < strong <= .0004 and hd_peak <= .045 and
                   moved_pointer(early, late))
        if (strong <= .00015 and hd_peak <= .045) or cursor or resampled or pointer:
            # Very small body changes with conflicting readable text deserve
            # review, as do exact pixels paired with contradictory OCR.
            if (aok and bok and meaningful_a - meaningful_b and meaningful_b - meaningful_a
                    and (hd_peak > .035 or np.array_equal(a,b))):
                return result()
            return result("near-visual-cursor" if pointer else "near-visual")

    # Retain conservative text/visual and progressive text reveal matching
    # only when OCR contains compatible evidence. No automatic photo reveal
    # merging: highly similar layouts are merely suggestions for review.
    if aok and bok and aw - bw:
        return result()
    if early.numbers and late.numbers and not early.numbers <= late.numbers:
        return result()
    if not (aok and bok):
        return result()
    if aw == bw and mean <= .013 and fraction <= .025 and peak <= .09:
        # Additional detailed guard against materially changed body pixels.
        hd = np.abs(early.detail-late.detail).max(axis=2)
        hd_tiles = hd.reshape(24, 12, 32, 12).mean(axis=(1,3)) / 255
        hd_body = hd[:DETAIL_BODY_ROWS]
        if (float((hd_body > 25).mean()) <= .0004 and
                float(hd_tiles[:-2].max()) <= .045 and
                float(hd_tiles[-2:,8:24].max()) <= .045):
            return result("text+visual")
    if aw != bw and not (aw - bw):
        colored = ((a.max(axis=2)-a.min(axis=2)>28) |
                   (b.max(axis=2)-b.min(axis=2)>28))
        if (mean <= .026 and fraction <= .065 and peak <= .22
                and float(((diff > 25) & colored).mean()) <= .002):
            return result("text-reveal")
    return result()


def pair(early, late):
    """Compatibility wrapper for callers interested only in classification."""
    return compare(early, late).match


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
    similarities = {}
    for i in range(len(order)):
        for j in range(i+1, len(order)):
            comparison = compare(feats[i], feats[j])
            similarities[i,j] = comparison.similarity
            if comparison.match:
                matches[i,j] = comparison.match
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
    representatives = [g[0] for g in groups]
    # Zooming/panning changes both apparent scale and crop aspect ratio, so
    # ordinary normalized pixel comparisons may report zero. Only look for
    # geometric similarity among kept groups, mainly image-only slides.
    # This evidence is advisory and never enters the duplicate graph.
    geometry = {}
    registered = {}
    for pos,i in enumerate(representatives):
        for j in representatives[pos+1:]:
            a,b = min(i,j),max(i,j)
            if (similarities[a,b] >= SUGGESTION_MINIMUM or
                    (feats[a].reliable and feats[b].reliable) or
                    quantity_conflict(feats[a],feats[b])):
                continue
            for k in (a,b):
                if k not in geometry:
                    geometry[k] = registration_feature(file_at(root,"slides/"+order[k]))
            hint = aligned_similarity(geometry[a],geometry[b])
            if hint is not None:
                registered[a,b] = hint
    for group in groups:
        last = group[0]
        rep = order[last]
        # Only suggest other kept groups; avoid filling the queue with
        # duplicate references. Sort ties by temporal distance, then index.
        similar = []
        for other in representatives:
            if other == last:
                continue
            score = similarities[min(last,other),max(last,other)]
            if score >= SUGGESTION_MINIMUM:
                similar.append((score, other))
        similar.sort(key=lambda t: (-t[0], abs(t[1]-last), t[1]))
        comment = f"{VERSION}: last of {len(group)} occurrence(s)"
        if similar:
            comment += "; similar (visual only): " + ", ".join(
                f"{order[j]} {score:.1f}%" for score,j in similar[:SUGGESTION_LIMIT])
        # Keep the existing visual-only suggestions distinct from the aligned
        # overlap score. Report each frame's coverage so a close-up is not
        # mistaken for a full-slide duplicate.
        zoom_hints = []
        for other in representatives:
            if other == last:
                continue
            hint = registered.get((min(last,other),max(last,other)))
            if hint is None:
                continue
            own,peer = ((hint.coverage_first,hint.coverage_second) if last < other
                        else (hint.coverage_second,hint.coverage_first))
            zoom_hints.append((hint.score,other,own,peer))
        zoom_hints.sort(key=lambda t: (-t[0],abs(t[1]-last),t[1]))
        if zoom_hints:
            comment += "; similar (zoom/pan): " + ", ".join(
                f"{order[j]} {score:.1f}% aligned (overlap {own:.0%}/{peer:.0%})"
                for score,j,own,peer in zoom_hints[:SUGGESTION_LIMIT])
        result[rep] = ("keep", comment)
        for i in group[1:]:
            score = similarities[i,last]
            result[order[i]] = ("duplicate", f"{VERSION}: {rep}; {matches[i,last]}; visual {score:.1f}%")

    return [(n, *result[n]) for n in names]


def run(root, roi_mode, apply, output_name="review.auto.tsv"):
    if not ALT_NAME.fullmatch(output_name) or (apply and output_name != "review.auto.tsv"):
        raise ValueError("Choose review.auto.tsv or review.auto-NAME.tsv for alternate review")
    rows = proposals(root, roi_mode)
    slides = root / "slides"
    dest = slides / ("review.tsv" if apply else output_name)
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
                raise ValueError(f"{output_name} already exists with different content; choose a fresh name")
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
    parser.add_argument("--output-name", default="review.auto.tsv",
                        help="Alternate TSV filename (review.auto-NAME.tsv); never overwrites a different file")
    args = parser.parse_args()
    try:
        run(args.out_dir.resolve(strict=True), args.roi_mode, args.apply, args.output_name)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Conservative Zoom browser screen-share crop proposals for extracted frames.

The banner is positive evidence only. Geometry is inferred from visible outer
edges, not the legacy hash mask or a fixed aspect ratio. Unknown is never absence.
This deliberately narrow profile does not certify that a crop is free of overlays.
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import unicodedata
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

Box = tuple[int, int, int, int]  # half-open pixel LTRB


@dataclass(frozen=True)
class Proposal:
    status: str
    reason: str
    banner: Box | None = None
    presentation_box: Box | None = None
    crop_box: Box | None = None
    review_required: bool = True


def runs(indices):
    """Return half-open runs of consecutive indices."""
    if not len(indices):
        return []
    return [(int(a[0]), int(a[-1]) + 1)
            for a in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)]


def green_banners(image: Image.Image) -> list[Box]:
    """Find broad saturated green strips, not thin green participant borders."""
    w, h = image.size
    a = np.asarray(image.convert('RGB'), dtype=np.int16)
    r, g, b = a.transpose(2, 0, 1)
    mask = (g >= 140) & (g - r >= 65) & (g - b >= 50)
    mask[:int(.04 * h)] = False
    mask[int(.70 * h):] = False
    candidates = []
    for y0, y1 in runs(np.flatnonzero(mask.sum(axis=1) >= .055 * w)):
        height = y1 - y0
        if not max(4, .008 * h) <= height <= .06 * h:
            continue
        columns = mask[y0:y1].sum(axis=0) >= .32 * height
        # Glyphs can create narrow gaps in an otherwise solid band.
        xs = np.flatnonzero(columns)
        if not len(xs):
            continue
        for block in np.split(xs, np.where(np.diff(xs) > max(2, .005 * w))[0] + 1):
            x0, x1 = int(block[0]), int(block[-1]) + 1
            width = x1 - x0
            if (.07 * w <= width <= .55 * w and width >= 4 * height
                    and mask[y0:y1, x0:x1].mean() >= .65):
                candidates.append((x0, y0, x1, y1))
    return candidates[:12]


def banner_phrase(text: str) -> bool:
    """No presenter name is needed or retained in the report."""
    s = unicodedata.normalize('NFKD', text.casefold().replace('ł', 'l'))
    s = re.sub(r'[^a-z]', '', s)
    return ('ogladaszekran' in s or
            ('screen' in s and ('youareviewing' in s or 'youreviewing' in s)))


def read_banner(image: Image.Image, box: Box, languages: str, threads: int) -> str:
    # Upscale the actual label (no neighbouring UI), use stdin, no scratch files.
    crop = ImageOps.autocontrast(image.crop(box).convert('L'))
    crop = crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.BICUBIC)
    crop = ImageOps.expand(crop, border=8, fill=255)
    buf = io.BytesIO()
    crop.save(buf, format='PNG')
    proc = subprocess.run(['tesseract', 'stdin', 'stdout', '-l', languages, '--psm', '7'],
                          input=buf.getvalue(), capture_output=True, check=True,
                          timeout=30, env=dict(os.environ, OMP_THREAD_LIMIT=str(threads)))
    return proc.stdout.decode('utf-8', errors='replace')


def geometry(image: Image.Image, banner: Box) -> Proposal:
    """Find content edges with dark exterior strips and long edge support.

    This profile is intentionally restricted to the dark-letterbox Zoom browser
    layout. Bright/edge-less or ambiguous layouts abstain. A full-width top strip
    is removed because this Zoom banner overlaps the presentation; it is recorded
    as a potentially clipped strip and always requires human review.
    """
    w, h = image.size
    bx0, by0, bx1, by1 = banner
    gray = np.asarray(image.convert('L'), dtype=np.int16)
    step = max(3, round(w * .003))
    y0 = by1 + max(3, round(h * .012))
    y1 = min(h - 2, by1 + round(.55 * h))
    if y1 - y0 < .25 * h:
        return Proposal('unknown', 'insufficient_search_height', banner)
    # For long vertical edges compare strips immediately inside/outside, requiring
    # dark exterior and contrast on most rows. This rejects interior image edges.
    p = gray[y0:y1, :]
    left, right = [], []
    for x in range(step, w - step):
        before = np.median(p[:, x-step:x], axis=1)
        after = np.median(p[:, x:x+step], axis=1)
        if x < bx0 and np.mean((before < 20) & (after - before >= 22)) >= .72:
            left.append(x)
        if x > bx1 and np.mean((after < 20) & (before - after >= 22)) >= .72:
            right.append(x)
    # Select the actual boundary in each edge cluster by direct edge strength.
    edge = np.median(np.abs(np.diff(p, axis=1)), axis=0)
    def peaks(xs):
        return [max(range(s, e), key=lambda x: (edge[x-1], -abs(x-(s+e-1)/2)))
                for s, e in runs(np.array(xs, dtype=int))]
    L, R = peaks(left), peaks(right)
    pairs = [(l, r) for l in L for r in R if r-l >= .30*w
             and l <= bx0 - .035*w and r >= bx1 + .035*w
             and abs((l+r)/2 - (bx0+bx1)/2) <= .13*(r-l)]
    if len(pairs) != 1:
        return Proposal('unknown', 'ambiguous_side_edges', banner)
    l, r = pairs[0]
    # Find upper and lower boundaries across the slide, excluding the label area
    # for the top edge; tolerate a small JPEG transition at each boundary.
    inner = gray[:, l+step:r-step]
    dy = np.abs(np.diff(inner, axis=0))
    strengths = np.median(dy, axis=1)
    top_candidates = [y for y in range(max(1, by0-round(.035*h)), min(by1, h-1))
                      if strengths[y-1] >= 12]
    if not top_candidates:
        return Proposal('unknown', 'no_supported_top_edge', banner)
    top = max(top_candidates, key=lambda x: strengths[x-1])
    bottom_candidates = []
    for y in range(max(top+round(.30*h), y0), min(h-step, by1+round(.85*h))):
        upper = np.median(inner[y-step:y], axis=0)
        lower = np.median(inner[y:y+step], axis=0)
        if np.mean((lower < 20) & (upper-lower >= 22)) >= .65 and strengths[y-1] >= 12:
            bottom_candidates.append(y)
    bottom_groups = runs(np.array(bottom_candidates, dtype=int))
    if len(bottom_groups) != 1:
        return Proposal('unknown', 'ambiguous_bottom_edge', banner)
    lo, hi = bottom_groups[0]
    bottom = max(range(lo, hi), key=lambda x: strengths[x-1])
    if not .30*h <= bottom-top <= .90*h:
        return Proposal('unknown', 'implausible_geometry', banner)
    # In this layout its adjacent Options menu ends at approximately the label
    # bottom. A small inward margin avoids green/gray JPEG edge bleed.
    crop_top = max(top, by1 + max(2, round(.002*h)))
    if crop_top-top > .065*h or bottom-crop_top < .30*h:
        return Proposal('unknown', 'excessive_top_trim', banner)
    return Proposal('presentation', 'zoom_banner_and_supported_edges_top_strip_trimmed',
                    banner, (l, top, r, bottom), (l, crop_top, r, bottom))


def propose(image: Image.Image, full_ocr: str, ocr: Callable[[Image.Image, Box], str]) -> Proposal:
    candidates = green_banners(image)
    if not candidates:
        return Proposal('unknown', 'no_green_banner')
    confirmed = []
    for box in candidates:
        if banner_phrase(ocr(image, box)):
            confirmed.append(box)
    if len(confirmed) != 1:
        # Full-frame text is corroboration, not spatial evidence: a green
        # slide graphic with a matching phrase elsewhere is not a valid banner.
        reason = 'banner_ambiguous' if confirmed else ('full_ocr_only' if banner_phrase(full_ocr) else 'banner_text_unconfirmed')
        return Proposal('unknown', reason)
    return geometry(image, confirmed[0])

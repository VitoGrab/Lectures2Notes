"""Conservative Zoom browser screen-share crop proposals for extracted frames.

The banner is positive evidence only. Geometry is inferred either from a
supported green share-frame rectangle or from legacy dark-letterbox edges,
not from the hash mask or a fixed aspect ratio. Unknown is never absence.
Neither profile certifies that a crop is free of overlays. A temporal fallback
may reuse a directly observed borderless rectangle, but never share evidence.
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
    shared_area_box: Box | None = None


def runs(indices):
    """Return half-open runs of consecutive indices."""
    if not len(indices):
        return []
    return [(int(a[0]), int(a[-1]) + 1)
            for a in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)]


def green_banners(image: Image.Image, min_green_red: int = 65) -> list[Box]:
    """Find broad saturated green strips, not thin green participant borders."""
    w, h = image.size
    a = np.asarray(image.convert('RGB'), dtype=np.int16)
    r, g, b = a.transpose(2, 0, 1)
    mask = (g >= 140) & (g - r >= min_green_red) & (g - b >= 50)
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
    def recognize(im):
        buf = io.BytesIO()
        ImageOps.expand(im, border=8, fill=255).save(buf, format='PNG')
        proc = subprocess.run(['tesseract', 'stdin', 'stdout', '-l', languages, '--psm', '7'],
                              input=buf.getvalue(), capture_output=True, check=True,
                              timeout=30, env=dict(os.environ, OMP_THREAD_LIMIT=str(threads)))
        return proc.stdout.decode('utf-8', errors='replace')
    first = recognize(crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.BICUBIC))
    if banner_phrase(first):
        return first
    # Small, compressed labels occasionally confuse l/i or other glyphs.
    # Retry only on the same local crop rather than trusting full-frame OCR.
    larger = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.BICUBIC)
    second = recognize(larger)
    if banner_phrase(second):
        return second
    return recognize(larger.point(lambda v: 255 if v >= 128 else 0))


@dataclass(frozen=True)
class ShareFrame:
    outer: Box
    inner: Box  # excludes the detected green bands themselves


def green_share_frames(image: Image.Image) -> list[ShareFrame]:
    """Find large thin four-sided green rectangles with continuous edge support.

    A relaxed green threshold handles compression and antialiased borders.
    Rectangular geometry alone is not Zoom evidence: propose() also requires
    a localized share-banner phrase at the upper edge.
    """
    w, h = image.size
    rgb = np.asarray(image.convert('RGB'), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    mask = ((g >= 100) & (g-r >= 24) & (g-b >= 24)
            & (g*5 > r*6) & (g*5 > b*6))
    # Thin coherent bands, not broad green artwork. A full-size share frame
    # has much longer edges than participant-tile active-speaker outlines.
    ys = [(a, b) for a, b in runs(np.flatnonzero(mask.sum(axis=1) >= .28*w))
          if b-a <= max(3, .012*h)]
    xs = [(a, b) for a, b in runs(np.flatnonzero(mask.sum(axis=0) >= .27*h))
          if b-a <= max(3, .012*w)]
    if len(xs) > 16:
        return []
    dark = rgb.max(axis=2) < 45

    def rectangles(local_edges: bool) -> list[ShareFrame]:
        frames = []
        for i, (x0, x1) in enumerate(xs):
            for x2, x3 in xs[i+1:]:
                width = x3-x0
                if width < .40*w or x1 >= x2:
                    continue
                horizontal = ys
                if local_edges:
                    # A green slide can merge all horizontal projections into
                    # one broad run. Look for thin top/bottom bands in the
                    # narrow inside strips just next to the two vertical
                    # edges; ignore the central slide (e.g. green artwork).
                    # Both sides must support the same band. This deliberately
                    # abstains if the strips themselves are solid green.
                    span = max(3, round(.025*width))
                    left_strip = mask[:, x1:x1+span]
                    right_strip = mask[:, x2-span:x2]
                    supported = ((left_strip.mean(axis=1) >= .65) &
                                 (right_strip.mean(axis=1) >= .65))
                    horizontal = [(a,b) for a,b in runs(np.flatnonzero(supported))
                                  if b-a <= max(3,.012*h)]
                if len(horizontal) > 16:
                    continue
                for j, (y0, y1) in enumerate(horizontal):
                    for y2, y3 in horizontal[j+1:]:
                        height = y3-y0
                        if height < .35*h or not .9 <= width/height <= 3.2:
                            continue
                        if y1 >= y2:
                            continue
                        if local_edges:
                            # This fallback is specifically for a letterbox.
                            # Reject a green slide's own vertical edge (which
                            # can also look thin after compression) by requiring
                            # dark inside strips along both proposed sides.
                            if min(dark[y1:y2, x1:x1+span].mean(),
                                   dark[y1:y2, x2-span:x2].mean()) < .80:
                                continue
                        # Top can be hidden by the view-options overlay. Bottom
                        # and sides must be strongly supported along their spans.
                        top = mask[y0:y1, x0:x3].any(axis=0).mean()
                        bottom = mask[y2:y3, x0:x3].any(axis=0).mean()
                        left = mask[y0:y3, x0:x1].any(axis=1).mean()
                        right = mask[y0:y3, x2:x3].any(axis=1).mean()
                        if top >= .70 and min(bottom, left, right) >= .84:
                            frames.append(ShareFrame((x0,y0,x3,y3), (x1,y1,x2,y2)))
        return frames

    # Preserve the established profile first; only use the side-local
    # fallback when the global projection cannot recover a rectangle.
    return rectangles(False) or rectangles(True)


def banner_on_frame(banner: Box, frame: ShareFrame, image_height: int) -> bool:
    x0, y0, x1, y1 = banner
    l, t, r, _ = frame.outer
    return (l <= x0 < x1 <= r and abs(y0-t) <= max(4, .018*image_height)
            and y1 > t and abs((x0+x1)/2-(l+r)/2) <= .16*(r-l))


def frame_banners(image: Image.Image, frame: ShareFrame, min_green_red: int = 65) -> list[Box]:
    """Find a label immediately below the green top edge if the old mask failed.

    Excluding the thin top band prevents a long frame line from merging into
    the label detection. The result still requires localized OCR.
    """
    w, h = image.size
    l,t,r,_ = frame.inner
    a = np.asarray(image.crop((l,t,r,min(h,t+round(.065*h)))).convert('RGB'), dtype=np.int16)
    red, green, blue = a.transpose(2,0,1)
    m = (green >= 140) & (green-red >= min_green_red) & (green-blue >= 50)
    candidates = []
    for y0,y1 in runs(np.flatnonzero(m.sum(axis=1) >= .055*w)):
        height = y1-y0
        if not max(4,.007*h) <= height <= .06*h:
            continue
        xs = np.flatnonzero(m[y0:y1].sum(axis=0) >= .32*height)
        if not len(xs):
            continue
        for block in np.split(xs, np.where(np.diff(xs) > max(2, .005*w))[0]+1):
            x0,x1 = int(block[0]),int(block[-1])+1
            width = x1-x0
            if (.07*w <= width <= .55*w and width >= 4*height
                    and m[y0:y1,x0:x1].mean() >= .65):
                box = (l+x0,t+y0,l+x1,t+y1)
                if banner_on_frame(box,frame,h):
                    candidates.append(box)
    if not candidates and min_green_red == 65:
        return frame_banners(image, frame, min_green_red=90)
    return candidates[:12]


def has_share_content(gray: np.ndarray) -> bool:
    """Reject nearly empty dark crops, including a small loading toast."""
    return bool(gray.size and np.mean(gray >= 45) >= .012)


def bordered_geometry(image: Image.Image, banner: Box, frame: ShareFrame) -> Proposal:
    """Recover a reviewable shared area and, where supported, a letterboxed slide."""
    w,h = image.size
    l,t,r,b = frame.inner
    pad = max(2, round(min(w,h)*.002))
    top = max(t+pad,banner[3]+pad)
    bottom = b-pad
    left,right = l+pad,r-pad
    def unknown(reason):
        return Proposal('unknown', reason, banner, shared_area_box=frame.outer)
    if top-t > .065*h or bottom-top < .30*h or right-left < .30*w:
        return unknown('bordered_implausible_geometry')
    gray = np.asarray(image.convert('L'),dtype=np.int16)
    interior = gray[top:bottom,left:right]
    # The initial "share started" transition is almost entirely dark, except
    # for a tiny toast. Do not treat it as a valid slide. A very dark slide
    # may also abstain; the original always remains available.
    if not has_share_content(interior):
        return unknown('bordered_dark_or_empty_share')

    # A conspicuous red Office ribbon followed by gray controls suggests an
    # editing layout. People also teach in this mode, so preserve the entire
    # shared application (including its controls) rather than trying to infer
    # inner slide edges or making a content/review decision here.
    a = np.asarray(image.crop((left,top,right,bottom)).convert('RGB'),dtype=np.int16)
    red,green,blue = a.transpose(2,0,1)
    ribbon = (red >= 110) & (red-green >= 40) & (red-blue >= 40)
    nh = len(a)
    ribbon_rows = ribbon[:max(1,round(.09*nh))].mean(axis=1)
    toolbar = a[round(.09*nh):round(.21*nh)]
    neutral = (toolbar.max(axis=2)-toolbar.min(axis=2) <= 18) & (toolbar.mean(axis=2) >= 120)
    if np.mean(ribbon_rows >= .60) >= .30 and neutral.mean() >= .65:
        return Proposal('presentation', 'zoom_border_editor_shared_area_top_trimmed',
                        banner, (left,t,right,b), (left,top,right,bottom),
                        shared_area_box=frame.outer)

    # Optional symmetric black side bars. Require near-edge dark columns
    # and direct long contrast at each inner edge. If this is not supported
    # keep the whole shared area instead of cutting dark slide content.
    sample = interior[max(1,round(.025*len(interior))):-max(1,round(.025*len(interior)))]
    dark = (sample < 30).mean(axis=0) >= .90
    non_dark = np.flatnonzero(~dark)
    reason = 'zoom_border_shared_area_top_trimmed'
    if len(non_dark):
        n = len(dark)
        a0,a1 = int(non_dark[0]),int(non_dark[-1])+1
        lw,rw = a0,n-a1
        step = max(2,round(w*.003))
        if (min(lw,rw) >= .015*n and abs(lw-rw) <= .08*n
                and a1-a0 >= .45*n and min(lw,rw) >= step
                and a1-a0 >= 2*step):
            before = np.median(sample[:,a0-step:a0],axis=1)
            after = np.median(sample[:,a0:a0+step],axis=1)
            before_r = np.median(sample[:,a1-step:a1],axis=1)
            after_r = np.median(sample[:,a1:a1+step],axis=1)
            if (np.mean((before < 30) & (after-before >= 22)) >= .55
                    and np.mean((after_r < 30) & (before_r-after_r >= 22)) >= .55):
                left,right = left+a0,left+a1
                reason = 'zoom_border_letterboxed_slide_top_trimmed'
    return Proposal('presentation',reason,banner,(left,t,right,b),(left,top,right,bottom),
                    shared_area_box=frame.outer)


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
    left, right, wide_left, wide_right, weak_left, weak_right = [], [], [], [], [], []
    span = max(3*step, round(.025*w))
    for x in range(step, w - step):
        before = np.median(p[:, x-step:x], axis=1)
        after = np.median(p[:, x:x+step], axis=1)
        if x < bx0:
            contrast = after-before
            strong = np.mean((before < 20) & (contrast >= 22)) >= .72
            weak = strong or np.mean((before < 20) & (contrast >= 12)) >= .72
            if strong:
                left.append(x)
            # A broad exterior strip distinguishes a real letterbox from a
            # narrow black border INSIDE a photograph. A dark photo edge may
            # have lower contrast; still require long, coherent support.
            if weak and x >= span and np.mean(p[:, x-span:x] < 20) >= .90:
                if strong:
                    wide_left.append(x)
                weak_left.append(x)
        if x > bx1:
            contrast = before-after
            strong = np.mean((after < 20) & (contrast >= 22)) >= .72
            weak = strong or np.mean((after < 20) & (contrast >= 12)) >= .72
            if strong:
                right.append(x)
            if weak and x+span <= w and np.mean(p[:, x:x+span] < 20) >= .90:
                if strong:
                    wide_right.append(x)
                weak_right.append(x)
    # Select the actual boundary in each edge cluster by direct edge strength.
    edge = np.median(np.abs(np.diff(p, axis=1)), axis=0)

    def peaks(xs):
        return [max(range(s, e), key=lambda x: (edge[x-1], -abs(x-(s+e-1)/2)))
                for s, e in runs(np.array(xs, dtype=int))]

    def edge_pairs(L, R):
        return [(l, r) for l in L for r in R if r-l >= .30*w
                and l <= bx0 - .035*w and r >= bx1 + .035*w
                and abs((l+r)/2 - (bx0+bx1)/2) <= .13*(r-l)]

    pairs = edge_pairs(peaks(left), peaks(right))
    reason = 'zoom_banner_and_supported_edges_top_strip_trimmed'
    if len(pairs) != 1:
        pairs = edge_pairs(peaks(wide_left), peaks(wide_right))
        reason = 'zoom_banner_and_wide_margin_edges_top_strip_trimmed'
        if not pairs:
            # At least one edge must retain the original contrast support.
            pairs = [(l, r) for l, r in edge_pairs(peaks(weak_left), peaks(weak_right))
                     if l in wide_left or r in wide_right]
            reason = 'zoom_banner_and_low_contrast_edges_top_strip_trimmed'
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
    if len(bottom_groups) > 1:
        # A photograph can also end with a narrow black border. Retain a
        # uniquely supported exterior margin rather than arbitrarily picking
        # the last or the strongest horizontal edge.
        depth = max(3*step, round(.025*h))
        bottom_groups = [(lo, hi) for lo, hi in bottom_groups
                         if any(y+depth <= h and np.mean(inner[y:y+depth] < 20) >= .90
                                for y in range(lo, hi))]
        if reason == 'zoom_banner_and_supported_edges_top_strip_trimmed':
            reason = 'zoom_banner_and_wide_margin_edges_top_strip_trimmed'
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
    if not has_share_content(gray[crop_top:bottom, l:r]):
        return Proposal('unknown', 'dark_or_empty_share', banner)
    return Proposal('presentation', reason, banner,
                    (l, top, r, bottom), (l, crop_top, r, bottom))


# Only these failures have a uniquely confirmed *current* local share label
# and an unresolved legacy (borderless) geometry. A missing/unconfirmed
# label, explicit dark share, or ambiguous green frame is a hard barrier.
INHERITABLE_REASONS = frozenset({
    'ambiguous_side_edges', 'no_supported_top_edge', 'ambiguous_bottom_edge',
})


def inherit_geometry(image: Image.Image, current: Proposal, anchor: Proposal) -> Proposal | None:
    """Revalidate a directly observed borderless rectangle on this frame.

    The caller checks source size, time/adjacency and non-chaining. This
    fallback requires fresh local label confirmation (current.banner),
    comparable banner position, dark exterior bands and some current edge
    support on all four boundaries. It does not impose an aspect ratio.
    """
    if (current.status != 'unknown' or current.reason not in INHERITABLE_REASONS
            or current.banner is None or anchor.status != 'presentation'
            or anchor.banner is None or anchor.presentation_box is None
            or anchor.crop_box is None or anchor.shared_area_box is not None
            or anchor.reason == 'zoom_inherited_geometry_top_strip_trimmed'):
        return None
    w, h = image.size
    bx0, by0, bx1, by1 = current.banner
    tol = (max(4, round(.008*w)), max(4, round(.008*h)))*2
    if any(abs(a-b) > d for a, b, d in zip(current.banner, anchor.banner, tol)):
        return None
    l, t, r, b = anchor.presentation_box
    step = max(3, round(.003*w))
    span = max(3*step, round(.025*w))
    depth = max(3*step, round(.025*h))
    crop_top = max(t, by1 + max(2, round(.002*h)))
    if (not (span <= l < bx0 < bx1 < r <= w-span and step <= t < b <= h-depth)
            or not .30*h <= b-t <= .90*h
            or crop_top-t > .065*h or b-crop_top < .30*h):
        return None
    gray = np.asarray(image.convert('L'), dtype=np.int16)
    if not has_share_content(gray[crop_top:b, l:r]):
        return None

    # A grown or shifted share must not be silently cropped: the outside
    # must remain dark over broad side bands and below the former slide.
    # A shrunken share is rejected by missing current edge support.
    y0 = crop_top + step
    y1 = b - step
    side = gray[y0:y1]
    central = gray[:, l+step:r-step]
    below = central[b:b+depth]
    if min(np.mean(side[:, l-span:l] < 20),
           np.mean(side[:, r:r+span] < 20),
           np.mean(below < 20)) < .90:
        return None

    def support(outside, inside, axis):
        outer = np.median(outside, axis=axis)
        inner = np.median(inside, axis=axis)
        return np.mean((outer < 20) & (inner-outer >= 8))

    left = support(side[:, l-step:l], side[:, l:l+step], 1)
    right = support(side[:, r:r+step], side[:, r-step:r], 1)
    bottom = support(central[b:b+step], central[b-step:b], 0)
    # Stay away from the label and adjacent Options menu. The far corners
    # of the upper edge remain useful even if the central slide is dark.
    corner = max(step, round(.20*(r-l)))
    top_out = np.concatenate((gray[t-step:t, l+step:l+corner],
                              gray[t-step:t, r-corner:r-step]), axis=1)
    top_in = np.concatenate((gray[t:t+step, l+step:l+corner],
                             gray[t:t+step, r-corner:r-step]), axis=1)
    top_support = np.mean(np.abs(np.median(top_in, axis=0) -
                                 np.median(top_out, axis=0)) >= 8)
    if (min(left, right) < .20 or max(left, right) < .55
            or bottom < .25 or top_support < .20):
        return None
    return Proposal('presentation', 'zoom_inherited_geometry_top_strip_trimmed',
                    current.banner, (l, t, r, b), (l, crop_top, r, b))


def propose(image: Image.Image, full_ocr: str, ocr: Callable[[Image.Image, Box], str]) -> Proposal:
    candidates = green_banners(image)
    frames = green_share_frames(image)
    # Stronger green dominance separates the vivid Zoom label from a
    # green/lime slide background that merged the original projection.
    # This is only a candidate: geometry and local OCR still gate it.
    if not candidates:
        candidates = green_banners(image, min_green_red=90)
    # Prefer the explicit share rectangle to incidental contrast transitions.
    # Only use a rectangle which actually meets a locally recognized banner.
    if frames:
        anchored = [(frame, box) for frame in frames for box in candidates
                    if banner_on_frame(box, frame, image.height)]
        for frame in frames:
            if not any(f == frame for f, _ in anchored):
                anchored.extend((frame, box) for box in frame_banners(image, frame))
        excluded = set(anchored)
        confirmed = [(frame, box) for frame, box in anchored
                     if banner_phrase(ocr(image, box))]
        if not confirmed:
            # Even a geometrically plausible full-height label can include
            # the thin green frame line, which disrupts OCR on compressed
            # recordings. Retry the label within the rectangle, not arbitrary
            # full-frame text.
            local = [(frame, box) for frame in frames for box in frame_banners(image, frame)
                     if (frame, box) not in excluded]
            confirmed = [(frame, box) for frame, box in local
                         if banner_phrase(ocr(image, box))]
        if len(confirmed) == 1:
            frame, box = confirmed[0]
            return bordered_geometry(image, box, frame)
        if confirmed:
            return Proposal('unknown', 'bordered_ambiguous_share_frame')
        # Don't fall through to the dark-letterbox heuristic when the new
        # border is present but its associated evidence is insufficient.
        return Proposal('unknown', 'bordered_banner_unconfirmed')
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

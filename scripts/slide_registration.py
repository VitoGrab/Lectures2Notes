"""Conservative zoom/pan similarity hints (never a duplicate decision).

Coarse multiscale registration preserves aspect ratio, locates a textured
central patch, then verifies RGB and edge agreement over the common area.
Only scale and translation are allowed; no rotation, shearing or model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve  # SciPy is also required by ImageHash.

HEIGHT = 112
MAX_WIDTH = 300
MIN_HISTOGRAM_OVERLAP = .35


@dataclass(frozen=True)
class RegistrationFeature:
    rgb: np.ndarray
    gray: np.ndarray
    histogram: np.ndarray
    image: Image.Image


@dataclass(frozen=True)
class AlignedSimilarity:
    score: float  # percent of overlapping pixels within RGB tolerance
    coverage_first: float  # fraction of first frame in that overlap
    coverage_second: float


def grayscale(rgb):
    return rgb @ np.array([.299, .587, .114], dtype=np.float32)


def registration_feature(path):
    with Image.open(path) as im:
        scale = min(HEIGHT/im.height, MAX_WIDTH/im.width)
        size = (max(1, round(im.width*scale)), max(1, round(im.height*scale)))
        image = im.convert('RGB').resize(size, Image.Resampling.LANCZOS)
    rgb = np.asarray(image, dtype=np.float32)
    bins = rgb.astype(np.int16)//32
    codes = bins[:,:,0]*64 + bins[:,:,1]*8 + bins[:,:,2]
    histogram = np.bincount(codes.ravel(), minlength=512)/codes.size
    return RegistrationFeature(rgb, grayscale(rgb), histogram, image)


def integral(a):
    # Float64 avoids catastrophic cancellation on large, nearly flat regions.
    return np.pad(a.astype(np.float64), ((1,0),(1,0))).cumsum(0).cumsum(1)


def window_sum(s, h, w):
    return s[h:,w:] - s[:-h,w:] - s[h:,:-w] + s[:-h,:-w]


def patch(gray):
    h,w = gray.shape
    ph,pw = round(.36*h),round(.36*w)
    if min(ph,pw) < 16:
        return None
    # Prefer the center, avoiding player controls. If it is nearly flat, try
    # two vertical offsets before abstaining. Do not match a blank background.
    for cy in (.46,.34,.60):
        y,x = round(cy*h-ph/2),round(.5*w-pw/2)
        pixels = gray[y:y+ph,x:x+pw]
        if pixels.std() >= 10:
            return Image.fromarray(pixels), x, y
    return None


def locate(target, target_sum, target_square_sum, template):
    """Best zero-mean normalized cross-correlation with a nonflat window."""
    h,w = template.shape
    t = template-template.mean()
    norm = float(np.sqrt((t*t).sum()))
    if norm < 4*math.sqrt(h*w):
        return None
    sums = window_sum(target_sum,h,w)
    variance = np.maximum(window_sum(target_square_sum,h,w)-sums*sums/(h*w),0)
    numer = fftconvolve(target,t[::-1,::-1],mode='valid')
    ncc = numer/np.maximum(np.sqrt(variance)*norm,1)
    ncc[variance < 16*h*w] = 0  # nearly flat target patches are not evidence
    y,x = np.unravel_index(ncc.argmax(),ncc.shape)
    return min(1.,float(ncc[y,x])),int(x),int(y)


def agreement(source, target, scale, x, y):
    """Verify the entire overlap, not just the patch used to align it."""
    ah,aw = source.gray.shape
    bh,bw = target.gray.shape
    # Margin avoids sampling beyond the image near a resampling boundary.
    x0,x1 = max(0,math.ceil(x)+2),min(bw,math.floor(x+aw*scale)-2)
    y0,y1 = max(0,math.ceil(y)+2),min(bh,math.floor(y+ah*scale)-2)
    if x1 <= x0 or y1 <= y0:
        return None
    area = (x1-x0)*(y1-y0)
    ca,cb = area/(scale*scale*aw*ah),area/(bw*bh)
    if min(ca,cb) < .20 or max(ca,cb) < .55:
        return None
    warped = source.image.transform((x1-x0,y1-y0),Image.Transform.AFFINE,
                (1/scale,0,(x0-x)/scale,0,1/scale,(y0-y)/scale),
                resample=Image.Resampling.BILINEAR)
    a = np.asarray(warped,dtype=np.float32)
    b = target.rgb[y0:y1,x0:x1]
    diff = np.abs(a-b).max(axis=2)
    score = float((diff <= 30).mean())
    if score < .85:
        return None
    ga,gb = grayscale(a),target.gray[y0:y1,x0:x1]
    # Require agreement also on informative edges, rather than letting a
    # large shared plain slide background dominate the score.
    edge = np.zeros(ga.shape,dtype=bool)
    edge[1:,:] |= (np.abs(np.diff(ga,axis=0))>12) | (np.abs(np.diff(gb,axis=0))>12)
    edge[:,1:] |= (np.abs(np.diff(ga,axis=1))>12) | (np.abs(np.diff(gb,axis=1))>12)
    if edge.sum() < max(40,.015*area):
        return None
    edge_score = float((diff[edge] <= 45).mean())
    if edge_score < .75:
        return None
    return (AlignedSimilarity(score*100,min(ca,1.),min(cb,1.)),edge_score)


def align(source, target):
    region = patch(source.gray)
    if region is None:
        return None
    template,x0,y0 = region
    ph,pw = template.height,template.width
    ts,tss = integral(target.gray),integral(target.gray**2)
    candidates = []
    seen = set()

    def try_scale(s):
        h,w = round(ph*s),round(pw*s)
        if ((h,w) in seen or min(h,w)<12 or
                h>=target.gray.shape[0] or w>=target.gray.shape[1]):
            return
        seen.add((h,w))
        resized = np.asarray(template.resize((w,h),Image.Resampling.BILINEAR))
        found = locate(target.gray,ts,tss,resized)
        if found is None:
            return
        ncc,x,y = found
        if ncc >= .82:
            s = (w/pw+h/ph)/2
            candidates.append((ncc,s,x-x0*s,y-y0*s))

    for s in np.geomspace(.48,2.25,18):
        try_scale(s)
    if not candidates:
        return None
    # Refine the most promising coarse scales. Rounded template dimensions
    # are deduplicated to bound the number of FFT correlations.
    for _,s,_,_ in sorted(candidates,reverse=True)[:3]:
        for z in np.linspace(.94,1.06,9):
            try_scale(s*z)
    verified = [v for ncc,s,x,y in sorted(candidates,reverse=True)[:12]
                if ncc >= .85 and (v := agreement(source,target,s,x,y)) is not None]
    if verified:
        return max(verified,key=lambda v:v[0].score/100+v[1])
    return None


def aligned_similarity(first, second):
    """Common-image suggestion under plausible zoom and translation, or None."""
    if np.minimum(first.histogram,second.histogram).sum() < MIN_HISTOGRAM_OVERLAP:
        return None
    forward = align(first,second)
    # A close match needs no reverse search. Otherwise try the other view:
    # the central template may have been clipped out of the first frame.
    if forward and forward[0].score >= 97 and forward[1] >= .92:
        return forward[0]
    reverse = align(second,first)
    if reverse and (not forward or reverse[0].score/100+reverse[1] > forward[0].score/100+forward[1]):
        r = reverse[0]
        return AlignedSimilarity(r.score,r.coverage_second,r.coverage_first)
    return forward[0] if forward else None

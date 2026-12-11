"""Seeded BPE budgets for a new, entirely masked score part."""
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from random import Random
import math
import re

from .canvas import LEADING

RANK = {"sparse": .20, "auto": .45, "dense": .80}


def quantile(values, q):
    return values[round((len(values)-1)*q)]


def new_part_budgets(score, cells, enc, density, seed):
    """Return (one-based bar, voice) mask counts, without reading scaffold bodies."""
    q = RANK[density]
    added = score.new_voices
    donors = [v for v in score.voices if v not in added]
    def bar_meter(i):
        return score.meters[i] if score.meters else "4/4"
    def fraction(i):
        nominal = score.nominal_units[i] if score.nominal_units else score.expected
        return float(score.target_units(i)/nominal)

    # Estimate full-bar BPE lengths from sounding cells. A rest-only part is
    # not evidence that the requested instrument should have a one-token budget.
    by_bar, by_meter = defaultdict(list), defaultdict(list)
    for i,row in enumerate(score.rows):
        for v in donors:
            body = LEADING.sub("",row[v],count=1)
            notes = re.sub(r'![^!]*!|"[^"]*"|\[[A-Za-z]:[^\]]*\]', "", body)
            if not re.search(r"[A-Ga-g]",notes):
                continue
            # Pickups inform their own bar, not the global full-bar prior.
            f = fraction(i)
            if f <= 0:continue
            n = max(1,len(enc(body)))/f
            by_bar[i].append(n)
            if .99 <= f <= 1.01:by_meter[bar_meter(i)].append(n)
    for vals in [*by_bar.values(),*by_meter.values()]:
        vals.sort()

    result = {}
    for v in sorted({v for v,b in cells}):
        rng = Random(f"phrase-v1:{seed}:{v}")
        bars = sorted({b-1 for w,b in cells if w==v})
        for (_,meter),group in groupby(enumerate(bars),lambda t:(t[1]-t[0],bar_meter(t[1]))):
            indices = [i for _,i in group]
            # No full sounding donors: use a small meter-scaled rhythmic prior.
            base = max(2,round(4*float(Fraction(meter))))
            distribution = by_meter.get(meter) or [max(1,base-1),base,base+1]
            center = quantile(distribution,q)
            # Bound the influence of unusually ornate/empty bars, not the
            # absolute size of every instrument's vocabulary.
            radius = max(1,round(center*.25))
            for j in range(0,len(indices),4):
                # One common drift for four bars, not four independent dice rolls.
                drift = rng.choices((-1,0,1),weights=(1,6,1))[0]
                for i in indices[j:j+4]:
                    local = quantile(by_bar[i],q) if by_bar[i] else center
                    trend = max(-radius,min(radius,.30*(local-center)+drift))
                    ideal = max(1,(center+trend)*fraction(i))
                    floor = math.floor(ideal)
                    result[i+1,v] = floor + int(rng.random() < ideal-floor)
    return result

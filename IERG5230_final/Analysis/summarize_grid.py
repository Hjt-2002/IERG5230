"""Reproduce the paired comparisons and the threshold sensitivity analysis.

All resampling is paired. One CSV row represents a clip and includes
results of every policy. The input CSVs can be recreated with replay_grid.py.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 5230
N_CLIP = 3000
N_GROUP = 10000
DATASETS = ("ucf101", "hmdb51")
PAIRS = [
    ("high", "adaptive"),
    ("default", "adaptive"),
    ("high", "adaptive_semantic_margin"),
    ("default", "adaptive_semantic_margin"),
    ("high", "current_high"),
    ("default", "current_default"),
    ("current_high", "adaptive"),
    ("current_default", "adaptive"),
    ("adaptive", "fixed_direct"),
    ("adaptive", "adaptive_policy"),
]

def branch(c,s):
    return {(50,70):"default",(70,80):"high"}.get((c,s),f"c{c:02d}_s{s:02d}")

GRID = [(c,s,branch(c,s)) for c in range(30,71,10) for s in range(60,81,5)]

def read_rows(root, ds):
    with (root/f"{ds}_paired.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = [dict(r,dataset=ds) for r in csv.DictReader(f)]
    assert len(rows) == len({r["clip"] for r in rows})
    return rows

def save(root, name, rows):
    with (root/name).open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def paired(ds, rows):
    """Class-stratified percentile intervals. Sampling order is class first."""
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["dataset"],r["label"]].append(i)
    rng = np.random.default_rng(SEED)
    diff = np.array([[int(r[a])-int(r[b]) for a,b in PAIRS] for r in rows],dtype=np.int16)
    draws = np.zeros((N_CLIP,len(PAIRS)),dtype=np.int32)
    by_class = []
    for indices in groups.values():
        idx = rng.choice(indices,size=(N_CLIP,len(indices)),replace=True)
        draws += diff[idx].sum(axis=1,dtype=np.int32)
        by_class.append(diff[indices].sum(axis=0))
    by_class = np.array(by_class)
    n = len(rows)
    lo,hi = np.quantile(100*draws/n,[.025,.975],axis=0)
    result = []
    for j,(a,b) in enumerate(PAIRS):
        m = dict(dataset=ds,clips=n,candidate=a,reference=b)
        for label,branch_id in [("candidate",a),("reference",b)]:
            for key,suffix in [("ok",""),("calls","_calls"),("images","_images")]:
                m[label+"_"+key] = sum(int(r[branch_id+suffix]) for r in rows)
        c,base = m["candidate_ok"],m["reference_ok"]
        wins,losses = int((diff[:,j]>0).sum()),int((diff[:,j]<0).sum())
        assert c-base == wins-losses
        m.update(candidate_pct=round(100*c/n,5),reference_pct=round(100*base/n,5),
                 wins=wins,losses=losses,both_correct=c-wins,both_wrong=n-base-wins,
                 delta_pp=round(100*(c-base)/n,5),ci_low_pp=round(float(lo[j]),5),
                 ci_high_pp=round(float(hi[j]),5),
                 fewer_calls_pct=round(100*(1-m["candidate_calls"]/m["reference_calls"]),5),
                 image_ratio=round(m["candidate_images"]/m["reference_images"],5),
                 classes_better=int((by_class[:,j]>0).sum()),
                 classes_worse=int((by_class[:,j]<0).sum()),
                 classes_tied=int((by_class[:,j]==0).sum()))
        result.append(m)
    return result

def group_bootstrap(ds,rows,rng):
    """Resample source-name groups and preserve each group's clip multiplicity."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    labels = [name for _,_,name in GRID]
    totals = np.array([[len(rs)] + [sum(int(r[k])-int(r["adaptive"]) for r in rs)
                                   for k in labels] for rs in groups.values()],dtype=np.int32)
    n = len(groups)
    # The same draws apply to every setting and to its paired token baseline.
    draws = np.concatenate([totals[rng.integers(0,n,(250,n))].sum(axis=1,dtype=np.int32)
                            for _ in range(N_GROUP//250)])
    point = 100*totals[:,1:].sum(axis=0)/len(rows)
    draws = 100*draws[:,1:]/draws[:,:1]
    se = draws.std(axis=0,ddof=1)
    assert np.all(se>0)
    zmax = np.max(np.abs((draws-point)/se),axis=1)
    lo,hi = np.quantile(draws,[.025,.975],axis=0)
    stats = []
    for j,(c,s,k) in enumerate(GRID):
        m = dict(dataset=ds,clips=len(rows),source_groups=n,confidence=c/100,similarity=s/100,
                 setting=k,match_count=sum(int(r[k]) for r in rows),
                 calls=sum(int(r[k+"_calls"]) for r in rows),
                 images=sum(int(r[k+"_images"]) for r in rows),
                 baseline_matches=sum(int(r["adaptive"]) for r in rows),
                 baseline_calls=sum(int(r["adaptive_calls"]) for r in rows),
                 delta_pp=float(point[j]),group_se_pp=float(se[j]),
                 group_ci_low_pp=float(lo[j]),group_ci_high_pp=float(hi[j]))
        assert abs(100*(m["match_count"]-m["baseline_matches"])/m["clips"]-m["delta_pp"]) < 1e-8
        stats.append(m)
    return stats,zmax

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parent/"data")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    a = parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    summary,grid,all_rows,maxima = [],[],[],[]
    rng = np.random.default_rng(SEED)
    for ds in DATASETS:
        rows = read_rows(a.data,ds)
        all_rows.extend(rows)
        summary.extend(paired(ds,rows))
        ds_rows,zmax = group_bootstrap(ds,rows,rng)
        grid.extend(ds_rows)
        maxima.append(zmax)
    summary.extend(paired("pooled",all_rows))
    # Use a single maximum for the two datasets and 25 settings per dataset.
    critical = float(np.quantile(np.maximum.reduce(maxima),.95))
    for m in grid:
        width = critical*m["group_se_pp"]
        m.update(simultaneous_low_pp=m["delta_pp"]-width,simultaneous_high_pp=m["delta_pp"]+width)
        for k,v in m.items():
            if isinstance(v,float):
                m[k] = round(v,5)
        if m["setting"] in ("default","high","c40_s80"):
            print(m["dataset"],m["setting"],m["match_count"],m["calls"],m["images"],
                  m["delta_pp"],"pointwise",m["group_ci_low_pp"],m["group_ci_high_pp"],
                  "simultaneous",m["simultaneous_low_pp"],m["simultaneous_high_pp"])
    print("Critical value",round(critical,5))
    save(a.out,"paired_summary.csv",summary)
    save(a.out,"thresholds.csv",grid)

if __name__=="__main__":
    main()


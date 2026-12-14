"""Create a presentation-size comparison chart from the two report tables."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
def read(filename):
    with (here/filename).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

rows = {(r["dataset"],r["setting"]):r for r in read("thresholds.csv")}
cost = {(r["dataset"],r["branch"]):float(r["mean_ms"]) for r in read("data/compute_times.csv")}
plt.rcParams.update({"font.family":"Segoe UI" if any(f.name=="Segoe UI" for f in font_manager.fontManager.ttflist) else "DejaVu Sans",
                     "pdf.fonttype":42,"axes.unicode_minus":True})
ink,gray,teal,muted,rule = "#112841","#476177","#006c62","#35566c","#d1dee6"
fig = plt.figure(figsize=(16,9),facecolor="white")
def txt(x,y,s,size=15,color=ink,weight="normal",ha="left",**kw):
    return fig.text(x,y,s,size=size,color=color,weight=weight,va="center",ha=ha,**kw)
def line(x1,y1,x2,y2,color=rule,lw=1,**kw):
    fig.add_artist(Line2D([x1,x2],[y1,y2],color=color,lw=lw,transform=fig.transFigure,**kw))
def signed(x):
    return f"{x:+.2f}".replace("-","−")
def xpos(value):
    return .567+(.815-.567)*(value+6)/16

txt(.04,.935,"Module 1 matched more clips on HMDB51",30,ink,"bold")
txt(.041,.87,"At the high thresholds, Module 1 made fewer visual requests on both datasets but sent more frames and used more compute time.",15,gray)
line(.04,.823,.96,.823,ink,1.4)
cols = [.04,.265,.34,.415,.508]
for x,t in zip(cols,["Policy","Match","Calls","Frames","Time (ms)"]):
    txt(x,.785,t,13,gray,"bold","left" if x==.04 else "right")
txt(.691,.785,"Match-rate change (percentage points)",13,gray,"bold","center")
txt(.963,.785,"Change [95% interval]",12,gray,"bold","right")
for tick in (-6,-4,-2,0,2,4,6,8,10):
    x = xpos(tick)
    txt(x,.739,str(tick).replace("-","−"),11,gray,"normal","center")
    for sy in (.612,.312):
        line(x,sy-.172,x,sy+.023,"#8297a5" if tick==0 else "#e7eef2",1.25 if tick==0 else .8, zorder=1)
for ds,base_y in [("hmdb51",.694),("ucf101",.394)]:
    sample = rows[ds,"high"]
    n = int(sample["clips"])
    b = int(sample["baseline_matches"]); calls = int(sample["baseline_calls"])
    line(.04,base_y+.034,.96,base_y+.034,rule,.95)
    txt(.04,base_y,f"{ds.upper()}   ·   {n:,} clips",15,ink,"bold")
    txt(.259,base_y,f"EdgeBoost-inspired token baseline     {100*b/n:.2f}% match    ·    {calls/n:.2f} calls    ·    {calls/n:.2f} frames    ·    {cost[ds,'adaptive']:,.0f} ms",13,gray)
    for j,(k,label) in enumerate([("high","High    0.70 / 0.80"),("c60_s80","0.60 / 0.80"),("default","Default    0.50 / 0.70")]):
        m = rows[ds,k]
        y = base_y-.082-j*.074
        dt,lo,hi = [float(m[key]) for key in ("delta_pp","simultaneous_low_pp","simultaneous_high_pp")]
        col = teal if k=="high" else muted
        weight = "bold" if k=="high" else "normal"
        entries = [label, f"{100*int(m['match_count'])/n:.2f}%", f"{int(m['calls'])/n:.2f}",
                   f"{int(m['images'])/n:.2f}",f"{cost[ds,k]:,.0f}"]
        for i,(x,entry) in enumerate(zip(cols,entries)):
            txt(x,y,entry,14,col,weight,"right" if i else "left")
        line(xpos(lo),y,xpos(hi),y,col,2.1,zorder=3)
        for val in (lo,hi):
            line(xpos(val),y-.007,xpos(val),y+.007,col,1.4,zorder=3)
        line(xpos(dt),y,xpos(dt),y,col,0,marker="o" if k=="high" else "s",markersize=9 if k=="high" else 7,zorder=4)
        txt(.962,y,f"{signed(dt)}  [{lo:.2f}, {hi:.2f}]".replace("-","−"),12,col,weight,"right")
line(.04,.119,.96,.119,ink,1.2)
txt(.04,.081,"Each row gives confidence and similarity thresholds. Calls, transmitted frames and mean compute time are per clip.",12,gray)
txt(.04,.042,"Bars show simultaneous 95% intervals across 50 comparisons from 10,000 paired resamples of source-name groups. Positive values favor Module 1.",12,gray)
fig.savefig(here/"module1_edgeboost.pdf",metadata={"Title":"Module 1 and the EdgeBoost-inspired token baseline","Author":"IERG5230"})
fig.savefig(here/"module1_edgeboost.png",dpi=150)
plt.close(fig)

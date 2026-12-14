"""Reconstruct Module 1 decisions from the project's cached VLM outputs.

Use the project's Python environment. Reads the original images for the
quiet-frame test and the locally cached phrase encoder. Never generates
new VLM replies. The output CSV contains no images or video filenames.
"""
import argparse
import csv
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

def branch_name(confidence, similarity):
    if (confidence, similarity) == (0.50, 0.70):
        return "default"
    if (confidence, similarity) == (0.70, 0.80):
        return "high"
    return f"c{round(100*confidence):02d}_s{round(100*similarity):02d}"

def group_name(clip, dataset):
    src = clip["source"]
    if dataset == "hmdb51":
        key = src.rsplit("_" + clip["label"] + "_", 1)[0]
    else:
        key = re.sub(r"_c[0-9]+\.avi$", "", src)
    assert key and key != src, src
    return key

def run(project, out):
    sys.path.insert(0, str(project.resolve()))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    import eval_stream as stream
    import vlm
    import torch
    torch.set_num_threads(4)
    vlm.load_phrase_encoder()
    summary = json.loads((stream.OUT/"summary.json").read_text("utf-8"))["datasets"]
    source = project/"eval_cooperation"
    out.mkdir(parents=True, exist_ok=True)
    similarity = stream.make_similarity()
    for ds in ("hmdb51", "ucf101"):
        b = stream.OUT/ds
        clips = json.loads((b/"clips.json").read_text("utf-8"))
        with (source/f"{ds}_per_clip.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        baseline = {r["clip"]:r for r in rows}
        assert len(baseline) == len(rows) == len(clips)
        assert {c["id"] for c in clips} == set(baseline)
        opts = [{"id":l, "en":stream.class_sentence(l), "zh":""}
                for l in sorted({c["label"] for c in clips})]
        @lru_cache(maxsize=None)
        def predict(phrase):
            return vlm.rank_text(phrase,opts,limit=1)[0]["id"] if phrase else None
        smol = stream.read_jsonl(b/"smol.jsonl")
        windows = stream.read_windows(b/"qwen_window.jsonl")
        settings = {branch_name(x["confidence"],x["similarity"]): x
                    for x in summary[ds]["sensitivity"]}
        assert len(settings)==25
        branches = [(name,x["confidence"],x["similarity"],True)
                    for name,x in settings.items()]
        branches.extend([("current_default",0.50,0.70,False),("current_high",0.70,0.80,False)])
        data, groups, skip_counts = [], {}, {k:0 for k in settings}
        print(ds,"preparing",len(clips),"clips",flush=True)
        for k in range(0,len(clips),250):
            for clip, frames in stream.load_prepared(clips[k:k+250],smol):
                label, cid = clip["label"], clip["id"]
                ref = baseline[cid]
                assert ref["label"] == label
                group = groups.setdefault(group_name(clip,ds),len(groups))
                r = {"clip":cid,"label":label,"group":group,"nframes":len(frames)}
                for name in ("adaptive","adaptive_semantic_margin","fixed","fixed_direct","adaptive_policy","qwen"):
                    val = ref[name]
                    calls = len(frames) if name == "qwen" else val["qwen_calls"]
                    r[name] = int(val["pred"]==label)
                    r[name+"_calls"] = calls
                    r[name+"_images"] = calls
                for name,conf,sim,buffered in branches:
                    def consult(start,end):
                        # The original generator selects its prompt by window length.
                        w = windows[(cid,start if buffered else end,end)]
                        assert w.get("compute_ms") is not None
                        return {"raw":w.get("raw") or "", "ms":float(w["compute_ms"])}
                    res = stream.walk_live(frames, "hybrid", conf,sim,consult,similarity)
                    r[name] = int(predict(vlm.canon(res["phrase"]))==label)
                    r[name+"_calls"] = res["uploads"]
                    r[name+"_images"] = res["frames_sent"] if buffered else res["uploads"]
                    if buffered:
                        skip_counts[name] += res["skips"]
                data.append(r)
            print(ds,len(data),flush=True)
        n = len(data)
        all_frames = sum(r["nframes"] for r in data)
        for name,expected in settings.items():
            totals = [sum(r[name+suffix] for r in data) for suffix in ("","_calls","_images")]
            assert expected["correct"] == totals[0] and expected["total"] == n, (ds,name,totals)
            assert round(totals[1]/n,4) == expected["mean_uploads"], (ds,name,totals)
            assert round(totals[2]/n,4) == expected["mean_frames_sent"], (ds,name,totals)
            assert round(skip_counts[name]/all_frames,4) == expected["skip_rate"], (ds,name,totals)
        with (out/f"{ds}_paired.csv").open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        print(ds,"verified 25 operating points;",len(groups),"source groups",flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[2]/"har_initial")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.project,args.out)


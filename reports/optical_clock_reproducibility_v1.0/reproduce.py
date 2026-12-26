# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Valerii Soboliev / HistoryLab
"""Exact decimal streaming verification; Python standard library only."""
import argparse
from collections import Counter
from decimal import Decimal,localcontext
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

SHA="1da17551f7a4920d5c1cd3df82d19ff28fc5afbadbd8390810af77393aed4989"
MD5="d72833aa30a5f43f500ca111329bf412"
FOLDER="PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten"
D=Decimal
LIMIT=D("1e-13")
PUBLISHED=D("1.072007373634205480")
U=D("2.7e-17")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    raw=a.archive.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA and hashlib.md5(raw).hexdigest()==MD5
    del raw
    with localcontext() as ctx, ZipFile(a.archive) as z:
        ctx.prec=60
        assert z.testzip() is None
        names=sorted(n for n in z.namelist() if n.endswith(".dat"))
        assert len(names)==328
        meta={}
        for s in z.read(f"{FOLDER}/{FOLDER}.yml").decode().splitlines():
            if ":" in s:
                k,v=s.strip().split(":",1)
                meta[k]=v.strip().strip("'").strip('"')
        nr=D(meta["numrhoBA"])/D(meta["denrhoBA"])
        scale=D(meta["sB"])/D(meta["nu0A"])
        summary={}; targeted=[]; sensitivity={v: [0,D(0)] for v in (D("1e-13"),D("1e-14"),D("1e-15"))}
        for n in names:
            folder=n.split("/")[0]
            state=summary.setdefault(folder,{"flags":Counter(),"valid":0,"over":0,"total":D(0),"sum_over":D(0),"min":None,"max":None,"files":0})
            state["files"]+=1
            with z.open(n) as f:
                for line in f:
                    if line.startswith(b"#") or not line.strip():continue
                    fields=line.split()
                    assert len(fields)>=3
                    flag=int(fields[2])
                    assert flag in (0,1,2)
                    state["flags"][flag]+=1
                    if flag==0:continue
                    v=D(fields[1].decode());t=D(fields[0].decode())
                    assert v.is_finite() and t.is_finite()
                    state["valid"]+=1;state["total"]+=v
                    state["min"]=v if state["min"] is None else min(v,state["min"])
                    state["max"]=v if state["max"] is None else max(v,state["max"])
                    if folder==FOLDER:
                        for threshold, stats in sensitivity.items():
                            if abs(v)>threshold:
                                stats[0]+=1
                                stats[1]+=v
                    if abs(v)>LIMIT:
                        state["over"]+=1;state["sum_over"]+=v
                        if folder==FOLDER:targeted.append({"source":n,"mjd":str(t),"delta":str(v),"flag":flag})
        assert len(summary)==16
        # Exact arithmetic: one sum per flag-1/2 row; subtraction is exact at this precision.
        st=summary[FOLDER];assert st["flags"][2]==0
        n,k,s,sx=st["valid"],st["over"],st["total"],st["sum_over"]
        allmean=s/n;trimmean=(s-sx)/(n-k)
        r0=nr+scale*allmean;r1=nr+scale*trimmean
        out={"source_sha256":SHA,"source_md5":MD5,
             "total_valid":sum(v["valid"] for v in summary.values()),
             "target":{"valid":n,"removed":k,"retained":n-k,"extreme_sum":str(sx),
                "all_mean":str(allmean),"filtered_mean":str(trimmean),
                "all_ratio":str(r0),"filtered_ratio":str(r1),
                "all_ratio_rounded":str(r0.quantize(PUBLISHED)),"filtered_ratio_rounded":str(r1.quantize(PUBLISHED)),
                "published_ratio":str(PUBLISHED),"published_u":str(U),
                "all_relative_difference":str(r0/PUBLISHED-1),
                "ratio_of_difference_to_u":str(abs(r0/PUBLISHED-1)/U)},
             "edges":{f:{k:str(v) if isinstance(v,D) else dict(v) if isinstance(v,Counter) else v for k,v in st.items()} for f,st in summary.items()},
             "target_extremes":targeted,
             "threshold_sensitivity":{str(threshold):{
                "removed": stats[0], "retained":n-stats[0],
                "ratio_rounded":str((nr+scale*((s-stats[1])/(n-stats[0]))).quantize(PUBLISHED))
             } for threshold,stats in sensitivity.items()},
             "extreme_dates":dict(sorted(Counter(int(D(row["mjd"])) for row in targeted).items()))}
        assert out["total_valid"]==7903540 and k==256
        assert all(v["over"]==0 for f,v in summary.items() if f!=FOLDER)
        assert out["target"]["filtered_ratio_rounded"]==str(PUBLISHED)
        a.output.write_text(json.dumps(out,indent=2)+"\n")
        print(json.dumps({k:v for k,v in out.items() if k not in ("target_extremes","edges")},indent=2))
        print("Extrema counts per comparison:")
        for f,st in summary.items():print(f,st["valid"],st["over"])
if __name__=="__main__":main()

"""Audit a real pilot without interpolating gaps or modifying source data."""
import csv
import json
from pathlib import Path
import sys

def audit(folder):
    def read(name):
        with (folder/name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    rows=read("raw_measurements.csv")
    t=[float(row["uptime_s"]) for row in rows]
    log=(folder/"sensor.log").read_text().splitlines()
    checks=[float(x.split()[1]) for x in log if x.startswith("CHECK ")]
    if any(b<=a for a,b in zip(t,t[1:])) or any(x["status"]!="Discharging" for x in rows):
        raise ValueError("Invalid sensor timestamps or status")
    gaps=[(a,b) for a,b in zip(t,t[1:]) if b-a>2]
    blocks=read("intervals.csv")
    original=(folder/"blocks.log").read_text().splitlines()
    if original!=["BLOCK,"+",".join(b.values()) for b in blocks]:
        raise ValueError("Mismatch with raw device intervals")
    if [r["method"] for r in blocks]!=["idle_before","warmup_lstm","lstm","warmup_int8","int8","idle_after"]:
        raise ValueError("Unexpected pilot intervals")
    metrics=[]
    prev=t[0]
    for row in blocks:
        start,end=int(row["start_ns"]),int(row["end_ns"])
        a,b=start/1e9,end/1e9
        seconds=(end-start)/1e9
        n=int(row["operation_count"])
        name=row["method"]
        if not prev<=a<b<=t[-1] or seconds<(5 if name.startswith("warmup") else 60):
            raise ValueError("Invalid phone timing")
        if n<0 or (n==0)!=name.startswith("idle"):
            raise ValueError("Invalid count")
        prev=b
        k=sum(x<b and y>a for x,y in gaps)
        metrics.append(dict(method=name,duration_s=seconds,operations=n,
                            operations_per_s=n/seconds if n else None,
                            latency_us=(end-start)/(1000*n) if n else None,
                            gaps_over_2s=k))
    report=dict(pilot=folder.name,formal_trials=0,energy_reported=False,
                samples=len(rows),duration_s=round(t[-1]-t[0],3),
                sampling_passed=not gaps and t[-1]-t[0]>=300,
                gaps=[dict(start_s=x,end_s=y,seconds=round(y-x,3),at_status_check=x in checks)
                      for x,y in gaps],blocks=metrics)
    (folder/"pilot_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(len(gaps),"gaps above two seconds")
    for m in metrics:
        if m["method"] in ("lstm","int8"):
            print(m)
    return report

if __name__=="__main__":
    audit(Path(sys.argv[1]))

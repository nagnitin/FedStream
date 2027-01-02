"""One session per invocation. Each attempt is kept in its own folder."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess as sp
import tempfile
import time
import run_pilot as rp
from check_ridge import HERE, SDK, find_jdk, sha
from record_idle import make_sampler, inspect_rows, HEADER

BASE=HERE.parent
METHODS="ridge personalized lstm int8 train_step summary solve blend".split()
SOURCES=[HERE/(name+".java") for name in
         "Benchmark RidgeCheck PersonalCheck FloatLstm Int8Lstm TrainStep InferencePilot".split()]
COLUMNS="phase,method,trial,start_ns,end_ns,operation_count,process_cpu_ms"


def prepare(root):
    from check_lstm import export
    from check_training import export_training
    home=find_jdk(False)
    dex=root/"benchmark.jar"
    inputs=HERE/"reference/inputs.json"
    files=[dex,inputs]
    for name in ("ridge","personal","lstm","int8","training"):
        r=json.loads((BASE/"results"/(name+"_verification.json")).read_bytes())
        if not r["passed"] or r["model"]!="RMX3999" or r["api"]!=36:
            raise ValueError("Missing passing Realme check for "+name)
        sources=r.get("sources") or {("RidgeCheck" if name=="ridge" else "FloatLstm"):r["source_sha256"]}
        for key,h in sources.items():
            if sha(HERE/(key+".java"))!=h:
                raise ValueError("Changed source: "+key)
        if name in ("ridge","personal"):
            if sha(inputs)!=r["inputs_sha256"]:
                raise ValueError("Changed Ridge inputs")
            continue
        payload=root/{"lstm":"fp.bin","int8":"int8.bin","training":"batch.bin"}[name]
        if name=="training":
            export_training(payload)
        else:
            export(payload,name=="int8")
        if sha(payload)!=r["payload_sha256"]:
            raise ValueError("Changed payload: "+name)
        files.append(payload)
    jar=SDK/"platforms/android-36/android.jar"
    sp.run([home/"bin/javac.exe","--release","8","-cp",jar,"-d",root,*SOURCES],check=True,timeout=60)
    sp.run([home/"bin/java.exe","-cp",SDK/"build-tools/36.0.0/lib/d8.jar","com.android.tools.r8.D8",
            "--min-api","26","--lib",jar,"--output",dex,*sorted((root/"fedstream").glob("*.class"))],
           check=True,timeout=90)
    print("Verified source and input hashes. Compiled all eight workloads.",flush=True)
    return files


def validate(folder,trial):
    raw=folder/"raw_measurements.csv"
    stats=inspect_rows(raw)
    with raw.open() as f:
        samples=list(csv.DictReader(f))
    blocks=[]
    for line in (folder/"blocks.log").read_text().splitlines():
        if not line.startswith("BLOCK,") or len(line.split(","))!=8:
            raise ValueError("Unexpected block output")
        blocks.append(line[6:])
    (folder/"intervals.csv").write_text(COLUMNS+"\n"+"\n".join(blocks)+"\n")
    order=[METHODS[(i+3*(trial-1))%8] for i in range(8)]
    expected=[("baseline","idle")] if not trial else [(p,m) for m in order for p in ("warmup","measure")]
    entries=list(csv.DictReader([COLUMNS]+blocks))
    if [(b["phase"],b["method"]) for b in entries]!=expected:
        raise ValueError("Unexpected order or incomplete run")
    prev=None
    for b in entries:
        start,end=int(b["start_ns"]),int(b["end_ns"])
        if int(b["trial"])!=trial or (prev and start-prev<3_000_000_000):
            raise ValueError("Trial or gap mismatch")
        if end-start < {"baseline":300,"warmup":2,"measure":60}[b["phase"]]*10**9:
            raise ValueError("Short interval")
        if not stats["start_uptime_s"]<=start/1e9<end/1e9<=stats["end_uptime_s"]:
            raise ValueError("Missing boundary coverage")
        if (int(b["operation_count"])<=0) if trial else (int(b["operation_count"])!=0):
            raise ValueError("Operation count mismatch")
        prev=end
    if trial==0:
        with (folder/"idle_baseline.csv").open("x",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=HEADER.split(","))
            writer.writeheader()
            writer.writerows(s for s in samples if start/1e9<=float(s["uptime_s"])<=end/1e9)
    return stats


def capture(folder,remote,trial,files):
    seconds=570 if trial else 330
    sampler=make_sampler(thermal=True).replace('-ge 305','-ge '+str(seconds)).replace('-ge 360000','-ge 600000')
    if '-ge '+str(seconds) not in sampler:
        raise ValueError("Sampler duration not configured")
    rp.adb("shell","sh","-n","-c",shlex.quote(sampler))
    info=dict(device="Realme 12 5G",model="RMX3999",os="Android 16",api=36,trial=trial,
              recording="phone_003",window_index=0,unit_validation="pending",transport="wireless ADB",
              clock="Boot elapsed time, /proc/uptime seconds and elapsedRealtimeNanos",
              source="battery sysfs",sampler="parallel thermal and display checks",
              training="Adam reset after warmup, persistent across updates inside each block",
              files={p.name:sha(p) for p in files+SOURCES+[Path(__file__),HERE/"record_idle.py"]},
              timing_checks_passed=False)
    meta=folder/"experiment_metadata.json"
    meta.write_text(json.dumps(info,indent=2))
    cmd=rp.target+["shell","-T"]
    worker=None
    checks=[]
    start=time.monotonic()
    with (folder/"sensor.log").open("x") as log,(folder/"blocks.log").open("xb") as blocks,(folder/"raw_measurements.csv").open("x") as raw:
        raw.write(HEADER+"\n")
        monitor=sp.Popen(cmd+["sh","-c",shlex.quote(sampler)],stdout=sp.PIPE,text=True)
        try:
            for line in monitor.stdout:
                line=line.strip()
                print(line,file=log,flush=True)
                if time.monotonic()-start>seconds+40:
                    raise TimeoutError("Sensor session timed out")
                if line.startswith("STOP"):
                    raise ValueError(line)
                if line.startswith("THERMAL "):
                    status=line.split()[-1]
                    print(round(time.monotonic()-start),"s elapsed, thermal status",status,flush=True)
                    if status.isdigit() and int(status)>=3:
                        raise ValueError("Severe thermal status")
                elif line.startswith("CHECK "):
                    checks.append(line)
                    if not re.search(r"mode=0 brightness=\d+ .*mWakefulness=Awake",line):
                        raise ValueError("Screen check failed")
                else:
                    fields=line.split(",")
                    if len(fields)!=8 or fields[6]!="Discharging":
                        raise ValueError("Unexpected sensor row: "+line)
                    print(line,file=raw,flush=True)
                    if worker is None:
                        if int(fields[5])<15:
                            raise ValueError("Battery below 15 percent")
                        remote_cmd=f"CLASSPATH={remote}/benchmark.jar app_process /system/bin fedstream.Benchmark {remote} {trial}"
                        worker=sp.Popen(cmd+[remote_cmd],stdout=blocks,stderr=sp.PIPE,text=True)
                        print("Session started. Leave the screen untouched.",flush=True)
                    if worker.poll() not in (None,0):
                        raise ValueError(worker.stderr.read()[-500:])
            if monitor.wait(timeout=10) or not worker or worker.wait(timeout=10) or len(checks)<seconds//30+1:
                raise ValueError("Incomplete session")
        finally:
            for proc in (worker,monitor):
                if proc and proc.poll() is None:
                    proc.kill()
                    proc.wait()
    stats=validate(folder,trial)
    info.update(timing_checks_passed=True,state_checks=checks,**stats)
    meta.write_text(json.dumps(info,indent=2))
    print("Timing checks passed:",stats)
    print("Saved:",folder)


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-only",action="store_true")
    mode.add_argument("--baseline",action="store_true")
    mode.add_argument("--trial",type=int,choices=[1,2,3])
    args=parser.parse_args()
    trial=args.trial or 0
    if not args.build_only:
        rp.target=rp.wireless_target()
    with tempfile.TemporaryDirectory() as tmp:
        files=prepare(Path(tmp))
        if args.build_only:
            return
        remote=rp.adb("shell","mktemp -d /data/local/tmp/fedbench.XXXXXXXX")
        if not re.fullmatch(r"/data/local/tmp/fedbench\.[A-Za-z0-9]+",remote):
            raise ValueError("Unexpected device path")
        try:
            for p in files:
                rp.adb("push",str(p),remote+"/"+p.name)
            rp.adb("shell",f"chmod 444 {remote}/benchmark.jar")
            print("Unplugged, fixed brightness, same Wi-Fi, timeout >=10 min. Return to Home now.")
            if input("Touch a blank area of the home screen, then immediately type READY here: ").strip()!="READY":
                return
            folder=BASE/"raw_measurements"/datetime.now(timezone.utc).strftime(f"formal_{trial}_%Y%m%dT%H%M%SZ")
            folder.mkdir(parents=True)
            print(folder.name,flush=True)
            capture(folder,remote,trial,files)
        finally:
            rp.adb("shell","rm -f "+" ".join(remote+"/"+p.name for p in files)+" && rmdir "+remote)


if __name__=="__main__":
    main()

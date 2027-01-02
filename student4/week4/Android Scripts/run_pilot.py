"""One Realme session for timing and sensor diagnostics only. No energy claims."""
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
import numpy as np

from check_ridge import ADB, HERE, SDK, find_jdk, sha
from record_idle import make_sampler, HEADER, inspect_rows
from pilot_audit import audit

BASE = HERE.parent
METHODS = ["idle_before", "warmup_lstm", "lstm", "warmup_int8", "int8", "idle_after"]
SOURCES = [HERE/(name+".java") for name in ("FloatLstm","Int8Lstm","InferencePilot")]

def wireless_target():
    devices=sp.check_output([ADB,"devices","-l"],text=True,timeout=15)
    matches=[]
    for line in devices.splitlines():
        fields=line.split()
        if len(fields)<2 or fields[1]!="device":
            continue
        serial=fields[0]
        if not ("_adb-tls-connect._tcp" in serial or re.search(r":\d+$",serial)):
            continue
        cmd=[ADB,"-s",serial]
        try:
            props=[sp.check_output(cmd+["shell","getprop",key],text=True,timeout=10,
                                   stderr=sp.DEVNULL).strip()
                   for key in ("ro.product.model","ro.build.version.sdk")]
        except (sp.CalledProcessError,sp.TimeoutExpired):
            continue
        if props==["RMX3999","36"]:
            matches.append(cmd)
    if not matches:
        raise SystemExit("Realme offline. On the same Wi-Fi, enable Wireless debugging. "
                         "Run adb connect with the IP and port on its main screen.")
    if len(matches)>1:
        raise SystemExit("Multiple matching connections. Leave only one Realme connection active.")
    print("Wireless Realme RMX3999, API 36 connected.")
    return matches[0]


def adb(*args):
    result=sp.run(target+list(args),capture_output=True,text=True,timeout=90)
    if result.returncode:
        raise SystemExit("ADB command failed. Check wireless connection and device authorization.")
    return result.stdout.strip()


def prepare(root):
    from check_lstm import export
    home = find_jdk(False)
    dex = root/"pilot.jar"
    files = [dex, root/"fp.bin", root/"int8.bin"]
    for method, payload in zip(("lstm","int8"),files[1:]):
        report = json.loads((BASE/"results"/(method+"_verification.json")).read_bytes())
        if not report["passed"] or report["model"]!="RMX3999" or report["api"]!=36:
            raise ValueError("No passing device check for "+method)
        export(payload, method=="int8")
        if sha(payload)!=report["payload_sha256"] or sha(SOURCES[int(method=="int8")])!=report["source_sha256"]:
            raise ValueError("Source or payload differs from verified "+method)
    sp.run([home/"bin/javac.exe","--release","8","-cp",SDK/"platforms/android-36/android.jar",
            "-d",root,*SOURCES],check=True,timeout=60)
    sp.run([home/"bin/java.exe","-cp",SDK/"build-tools/36.0.0/lib/d8.jar","com.android.tools.r8.D8",
            "--min-api","26","--lib",SDK/"platforms/android-36/android.jar","--output",dex,
            *[root/"fedstream"/(s.stem+".class") for s in SOURCES]],check=True,timeout=90)
    print("DEX compiled. Both payloads and model sources match phone verification.",flush=True)
    return files


def summarize(folder):
    raw = folder/"raw_measurements.csv"
    stats = inspect_rows(raw)
    with raw.open() as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["uptime_s"]) for r in rows])
    current = np.array([float(r["current_raw"]) for r in rows])
    charge = np.array([int(r["charge_counter_raw"]) for r in rows])
    temp = np.array([float(r["temp_raw"])/10 for r in rows])
    with (folder/"intervals.csv").open() as f:
        blocks = list(csv.DictReader(f))
    if [b["method"] for b in blocks]!=METHODS:
        raise ValueError("Missing or unexpected blocks")
    prev = t[0]
    for b in blocks:
        a,e = int(b["start_ns"])/1e9,int(b["end_ns"])/1e9
        name,n = b["method"],int(b["operation_count"])
        if not (prev<=a<e<=t[-1]) or e-a<(5 if name.startswith("warmup") else 60):
            raise ValueError("Timing or sensor coverage failed for "+name)
        if (n==0)!=name.startswith("idle") or n<0:
            raise ValueError("Unexpected operation count")
        prev=e
        times=np.r_[a,t[(t>a)&(t<e)],e]
        mean=np.trapezoid(np.interp(times,t,current),times)/(e-a)
        print(name,"count",n,"seconds",round(e-a,3),"mean raw current",round(mean,2))
    print(stats)
    print("Temperature C",temp.min(),temp.max(),"counter change (raw)",charge[0]-charge[-1])
    print("Pilot only. No calibrated energy or formal trials.")


def collect(folder,remote,files):
    # Same sysfs read sequence, checks and clock as the controlled idle run.
    # Add a thermal status snapshot at each check. Do not assume missing means zero.
    sampler=make_sampler(thermal=True)
    adb("shell","sh","-n","-c",shlex.quote(sampler))
    info=dict(phase="pilot",monitor="parallel_status_v2",formal_trials=0,model="RMX3999",api=36,recording="phone_003",
              window_index=0,unit_validation="pending",clock="Android boot elapsed time including sleep",
              sampling="sysfs /proc/uptime seconds",interval_clock="elapsedRealtimeNanos",
              files={p.name:sha(p) for p in files+SOURCES},baseline="idle_baseline.csv")
    meta=folder/"experiment_metadata.json"
    meta.write_text(json.dumps(info,indent=2))
    cmd=target+["shell","-T"]
    with (folder/"sensor.log").open("x") as log, (folder/"blocks.log").open("xb") as intervals, (folder/"raw_measurements.csv").open("x") as raw:
        raw.write(HEADER+"\n")
        worker=None
        monitor=sp.Popen(cmd+["sh","-c",shlex.quote(sampler)],stdout=sp.PIPE,text=True)
        checks=[]
        started=time.monotonic()
        try:
            for line in monitor.stdout:
                line=line.strip()
                log.write(line+"\n")
                log.flush()
                if line.startswith("STOP"):
                    raise ValueError(line)
                if line.startswith("THERMAL "):
                    print(line,flush=True)
                    status=line.split()[-1]
                    if status.isdigit() and int(status)>=3:
                        raise ValueError("Severe or greater thermal status")
                elif line.startswith("CHECK "):
                    checks.append(line)
                    if "brightness=2199 " not in line:
                        print("Brightness differs from earlier baseline. Use within-pilot idle only.",flush=True)
                else:
                    fields=line.split(",")
                    if len(fields)!=8 or fields[6]!="Discharging":
                        raise ValueError("Unexpected sensor row: "+line)
                    raw.write(line+"\n")
                    raw.flush()
                    if worker is None:
                        if int(fields[5])<15:
                            raise ValueError("Battery below 15%. Recharge and cool before retrying.")
                        command=f"CLASSPATH={remote}/pilot.jar app_process /system/bin fedstream.InferencePilot {remote}"
                        worker=sp.Popen(cmd+[command],stdout=intervals,stderr=sp.PIPE,text=True)
                        print("Pilot started. Leave phone untouched until completion.",flush=True)
                    if worker.poll() not in (None,0):
                        raise ValueError("Phone process failed: "+worker.stderr.read()[-500:])
                if time.monotonic()-started>350:
                    raise TimeoutError("Sensor session timeout")
            if monitor.wait(timeout=10) or not worker or worker.wait(timeout=10) or len(checks)<12:
                raise ValueError("Session incomplete. Preserve diagnostics.")
        finally:
            for proc in (worker,monitor):
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait()
    # Retain original Android output and strip only its explicit row prefix.
    path=folder/"intervals.csv"
    lines=(folder/"blocks.log").read_text().splitlines()
    if not all(s.startswith("BLOCK,") for s in lines):
        raise ValueError("Unexpected Android interval output")
    path.write_text("method,start_ns,end_ns,operation_count,process_cpu_ms\n"+"\n".join(s[6:] for s in lines)+"\n")
    report=audit(folder)
    if not report["sampling_passed"]:
        print("Sampling check failed. See pilot_audit.json. Keep performance results only.")
        return
    summarize(folder)
    info.update(timing_checks_passed=True,state_checks=checks)
    meta.write_text(json.dumps(info,indent=2))


def main():
    global target
    parser=argparse.ArgumentParser()
    parser.add_argument("--build-only",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    if args.check_only or not args.build_only:
        target=wireless_target()
        if args.check_only:
            print(adb("shell","cd /sys/class/power_supply/battery && cat status capacity temp"))
            return
    with tempfile.TemporaryDirectory() as tmp:
        files=prepare(Path(tmp))
        if args.build_only:
            return
        if adb("shell","getprop","ro.product.model")!="RMX3999" or adb("shell","getprop","ro.build.version.sdk")!="36":
            raise SystemExit("Expected RMX3999 API 36")
        if input("Unplugged, steady Wi-Fi, home screen, manual brightness, 10 min timeout. Type READY: ").strip()!="READY":
            return
        folder=BASE/"raw_measurements"/datetime.now(timezone.utc).strftime("pilot_%Y%m%dT%H%M%SZ")
        folder.mkdir(parents=True)
        print("Pilot folder:",folder.name,flush=True)
        remote=adb("shell","mktemp -d /data/local/tmp/fedpilot.XXXXXXXX")
        if not re.fullmatch(r"/data/local/tmp/fedpilot\.[A-Za-z0-9]+",remote):
            raise ValueError("Unexpected phone path")
        try:
            for p in files:
                adb("push",str(p),remote+"/"+p.name)
            adb("shell",f"chmod 444 {remote}/pilot.jar")
            collect(folder,remote,files)
        finally:
            adb("shell","rm -f "+" ".join(remote+"/"+p.name for p in files)+" && rmdir "+remote)


if __name__=="__main__":
    main()

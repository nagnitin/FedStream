"""Temporary no-permission probe. Keep raw readings and missing fields unscaled."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import secrets
import statistics
import subprocess as sp
import tempfile
import zipfile
from check_ridge import ADB, HERE, SDK, find_jdk

PKG = "org.fedstream.sensorprobe"
API = "elapsed_ns,current_now,current_avg,charge_counter,energy_counter,voltage,temp,level,scale,status,plugged,thermal,end_ns"
SYS = "uptime_s,current_now,voltage_now,charge_counter,temp,capacity,status,end_s"
SHELL = """
cd /sys/class/power_supply/battery || exit 1
n=0
while [ "$n" -lt 37 ]; do
    read t rest < /proc/uptime || exit 2
    read i < current_now && read v < voltage_now && read q < charge_counter &&
    read b < temp && read p < capacity && read s < status || exit 3
    read end rest < /proc/uptime || exit 4
    echo "$t,$i,$v,$q,$b,$p,$s,$end"
    n=$((n+1))
    sleep 1
done
"""


def build(tmp):
    home = find_jdk(False)
    tools = SDK/"build-tools/36.0.0"
    jar = SDK/"platforms/android-36/android.jar"
    src = HERE/"probe"
    java = home/"bin/java.exe"
    apk = tmp/"probe.apk"
    def run(*cmd, **kw):
        sp.run(cmd, check=True, timeout=90, **kw)
    run(home/"bin/javac.exe","--release","8","-cp",jar,"-d",tmp,src/"Probe.java")
    run(java,"-cp",tools/"lib/d8.jar","com.android.tools.r8.D8","--min-api","29",
        "--lib",jar,"--output",tmp,tmp/"org/fedstream/sensorprobe/Probe.class")
    run(tools/"aapt2.exe","link","-I",jar,"--manifest",src/"AndroidManifest.xml",
        "-o",tmp/"unsigned.apk")
    with zipfile.ZipFile(tmp/"unsigned.apk","a") as z:
        z.write(tmp/"classes.dex","classes.dex",compress_type=zipfile.ZIP_DEFLATED)
    run(tools/"zipalign.exe","4",tmp/"unsigned.apk",tmp/"aligned.apk")
    env = dict(os.environ, FS_LOCAL_KEY=secrets.token_hex(22))
    key = tmp/"temp.p12"
    run(home/"bin/keytool.exe","-genkeypair","-keystore",key,"-storepass:env","FS_LOCAL_KEY",
        "-alias","probe","-dname","CN=FedStream Local Probe","-keyalg","RSA","-keysize","2048",
        "-validity","3",env=env)
    signer = [java,"-jar",tools/"lib/apksigner.jar"]
    run(*signer,"sign","--ks",key,"--ks-pass","env:FS_LOCAL_KEY","--out",apk,tmp/"aligned.apk",env=env)
    run(*signer,"verify",apk)
    print("Probe APK built and signature verified.",flush=True)
    return apk


def adb(*args):
    return sp.check_output([ADB,"-e",*args],text=True,timeout=90).strip()


def capture(apk):
    if adb("shell","getprop","ro.product.model") != "RMX3999":
        raise SystemExit("Expected wireless RMX3999")
    if adb("shell","pm","list","packages",PKG).splitlines().count("package:"+PKG):
        raise SystemExit("Probe package already present. No changes made.")
    installed = adb("install",str(apk))
    if "Success" not in installed:
        raise SystemExit(installed)
    try:
        print("Reading both sources for about 40 seconds. Leave the phone unplugged.",flush=True)
        with sp.Popen([ADB,"-e","shell","-T",SHELL],stdout=sp.PIPE,text=True) as proc:
            try:
                result = adb("shell","am","instrument","-w",PKG+"/.Probe")
                shell,_ = proc.communicate(timeout=55)
            finally:
                if proc.poll() is None:
                    proc.kill()
        if proc.returncode:
            raise SystemExit("Battery sysfs read failed")
    finally:
        print("Probe removal:",adb("uninstall",PKG))
    api = [s[3:] for s in result.splitlines() if s.startswith("FS,")]
    if not api:
        raise SystemExit("No BatteryManager samples returned. "+result[-300:])
    return api, shell.strip().splitlines()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--build-only",action="store_true")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        apk=build(Path(folder))
        if args.build_only:
            return
        api,sysfs=capture(apk)
    out=HERE.parent/"raw_measurements"/datetime.now(timezone.utc).strftime("probe_%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    print("Saved under", out.name)
    for name,header,rows in [("battery_manager",API,api),("sysfs",SYS,sysfs)]:
        if any(len(row.split(","))!=len(header.split(",")) for row in rows):
            raise ValueError(f"Unexpected {name} output")
        (out/(name+".csv")).write_text("\n".join([header]+rows)+"\n",encoding="utf-8")
        items=list(csv.DictReader([header]+rows))
        print(name,len(items),"samples. Raw ranges:")
        for field in header.split(",")[1:-1]:
            v=[item[field] for item in items if item[field]]
            if name=="sysfs" and field=="status":
                print(field,sorted(set(v)))
            elif v:
                nums=list(map(int,v))
                print(field,min(nums),statistics.median(nums),max(nums),"missing",len(items)-len(v))
            else:
                print(field,"unavailable")
    if len(api)!=31 or len(sysfs)!=37:
        raise SystemExit("Incomplete capture. Inspect saved files.")


if __name__=="__main__":
    main()

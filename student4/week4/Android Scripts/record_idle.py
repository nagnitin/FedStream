"""Record a prospective screen-on baseline. Never convert unverified raw units."""
import csv
import datetime as dt
import json
import math
import re
import shlex
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ADB = Path(r"D:\Android\Sdk\platform-tools\adb.exe")
HEADER = "uptime_s,current_raw,voltage_raw,charge_counter_raw,temp_raw,capacity_pct,status,read_end_s"

# Keep the original idle script available for reproducibility.
ORIGINAL_SAMPLER = r"""
cd /sys/class/power_supply/battery || exit 2
check_state() {
    mode=$(settings get system screen_brightness_mode)
    bright=$(settings get system screen_brightness)
    timeout_ms=$(settings get system screen_off_timeout)
    awake=$(dumpsys power | sed -n '/^[[:space:]]*mWakefulness=/p')
    supplies=$(dumpsys battery | grep 'powered:')
    echo "CHECK $t mode=$mode brightness=$bright timeout_ms=$timeout_ms $awake"
    case "$awake" in *mWakefulness=Awake*) ;; *) echo 'STOP Screen is not awake or state unavailable'; exit 3;; esac
    [ "$mode" = 0 ] && [ -n "$bright" ] && [ "$bright" != null ] || { echo 'STOP Disable automatic brightness'; exit 4; }
    [ "$timeout_ms" -ge 360000 ] || { echo 'STOP Set screen timeout to 10 minutes or more'; exit 5; }
    [ "$bright" = "$initial" ] || { echo 'STOP Brightness changed'; exit 6; }
    case "$supplies" in *true*|'') echo 'STOP External power detected or power state unknown'; exit 7;; esac
}
[ "$(getprop ro.product.model)" = RMX3999 ] || { echo 'STOP Expected RMX3999'; exit 8; }
initial=$(settings get system screen_brightness)
read t rest < /proc/uptime
check_state
read t rest < /proc/uptime
start=${t%.*}
next=30
while true; do
    read t rest < /proc/uptime || exit 9
    read c < current_now && read v < voltage_now && read q < charge_counter &&
    read b < temp && read p < capacity && read s < status || exit 10
    read end rest < /proc/uptime || exit 11
    echo "$t,$c,$v,$q,$b,$p,$s,$end"
    [ "$s" = Discharging ] || { echo 'STOP Phone is not discharging'; exit 12; }
    elapsed=$((${t%.*}-start))
    if [ "$elapsed" -ge 305 ]; then check_state; break; fi
    if [ "$elapsed" -ge "$next" ]; then check_state; next=$((next+30)); fi
    sleep 1
done
"""


def make_sampler(thermal=False):
    """Keep slow dumpsys commands out of the sampling loop on the phone."""
    script = ORIGINAL_SAMPLER
    if thermal:
        script = script.replace('    mode=$(', r'''    thermal=$(dumpsys thermalservice 2>/dev/null | sed -n 's/^[[:space:]]*Thermal Status: *//p')
    echo "THERMAL $t ${thermal:-unknown}"
    mode=$(''')
    # A subshell gets a copy of t. Each check emits short, newline-delimited
    # records on the shared pipe. Wait for the previous job before reusing it.
    prefix, marker, _ = script.partition('    if [ "$elapsed" -ge 305 ]')
    if not marker:
        raise RuntimeError("Missing sampler termination condition")
    return prefix.replace("next=30", "check_pid=\nnext=30") + r'''
    if [ "$elapsed" -ge 305 ]; then
        if [ -n "$check_pid" ]; then wait "$check_pid" || exit 13; fi
        check_state
        break
    fi
    if [ "$elapsed" -ge "$next" ]; then
        if [ -n "$check_pid" ]; then wait "$check_pid" || exit 13; fi
        ( check_state ) &
        check_pid=$!
        next=$((next+30))
    fi
    sleep 1
done
'''


SAMPLER = make_sampler()


def inspect_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != HEADER.split(",") or len(rows) < 3:
        raise ValueError("Missing sensor header or samples")
    times, ends = [], []
    for row in rows[1:]:
        if len(row) != 8 or row[6] != "Discharging":
            raise ValueError("Incomplete or non-discharging row")
        t, current, voltage, charge, temp, pct, end = map(float, row[:6]+row[7:])
        if not all(map(math.isfinite, (t, current, voltage, charge, temp, pct, end))):
            raise ValueError("Nonfinite reading")
        if end < t or (ends and t < ends[-1]) or voltage <= 0 or not 0 <= pct <= 100:
            raise ValueError("Invalid timing, voltage or percentage")
        times.append(t)
        ends.append(end)
    gaps = [b-a for a, b in zip(times, times[1:])]
    duration = times[-1]-times[0]
    if min(gaps) <= 0 or duration < 300 or max(gaps) > 2:
        raise ValueError(f"Timing check failed: {duration:.2f} seconds, largest gap {max(gaps):.2f} s")
    return dict(samples=len(times), start_uptime_s=times[0], end_uptime_s=times[-1],
                duration_s=round(duration, 3), max_gap_s=round(max(gaps), 3),
                frequency_Hz=round(len(gaps)/duration, 4))


def finalize(log, target, metadata):
    warning = "Failed to write while dumping service power: Broken pipe"
    lines = log.read_text(encoding="utf-8").splitlines()
    checks = [s for s in lines if s.startswith("CHECK ")]
    parsed = [re.fullmatch(r"CHECK ([0-9.]+) mode=0 brightness=(\d+) timeout_ms=(\d+)\s+mWakefulness=Awake", s)
              for s in checks]
    if (len(checks) < 12 or not all(parsed) or len({m[2] for m in parsed}) != 1
            or any(int(m[3]) < 360000 for m in parsed)):
        raise ValueError("Screen setup checks incomplete or inconsistent")
    times = [float(m[1]) for m in parsed]
    if any(not 0 < b-a <= 35 for a,b in zip(times,times[1:])):
        raise ValueError("Unexpected spacing of screen checks")
    rows = [s for s in lines if s != warning and not s.startswith("CHECK ")]
    import tempfile
    payload = ("\n".join([HEADER]+rows)+"\n").encode()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)/"candidate.csv"
        tmp.write_bytes(payload)
        stats = inspect_rows(tmp)
    if times[0] > stats["start_uptime_s"] or times[-1] < stats["end_uptime_s"]:
        raise ValueError("Checks do not cover full measurement")
    info = dict(stats, device="RMX3999", phase="idle", clock="/proc/uptime",
                source="/sys/class/power_supply/battery", unit_validation="pending",
                transport="wireless ADB", operator_confirmed_setup=True,
                state_checks=checks, log=log.name, recording=target.name,
                excluded_diagnostics={warning:lines.count(warning)})
    with target.open("xb") as out:
        out.write(payload)
    with metadata.open("x", encoding="utf-8") as out:
        json.dump(info, out, indent=2)
    print("Saved", target.name, stats)


def main():
    target = ROOT / "idle_baseline.csv"
    metadata = ROOT / "idle_baseline_metadata.json"
    if target.exists() or metadata.exists():
        raise ValueError("Existing baseline preserved. Review it before recording again.")
    if len(sys.argv) == 3 and sys.argv[1] == "--recover":
        log = ROOT / "raw_measurements" / Path(sys.argv[2]).name
        return finalize(log, target, metadata)
    if len(sys.argv) != 1:
        raise ValueError("Use --recover LOG_NAME or no arguments")
    if not ADB.exists():
        raise ValueError(f"ADB missing at {ADB}")
    cmd = [str(ADB), "-e"]
    result = subprocess.run(cmd+["get-state"], capture_output=True, timeout=15)
    if result.returncode or result.stdout.strip() != b"device":
        raise ValueError("Connect exactly one wireless ADB device and retry.")
    quoted = shlex.quote(SAMPLER)
    check = subprocess.run(cmd+["shell", "-T", "sh", "-n", "-c", quoted],
                           capture_output=True, timeout=15)
    if check.returncode:
        raise ValueError("Phone shell preflight failed: " + check.stderr.decode(errors="replace"))
    print("Use a static home screen, steady Wi-Fi, manual brightness and 10-minute timeout.")
    print("Unplug all cables. Close unnecessary apps. Leave the phone untouched.")
    if input("Type READY to confirm and begin: ").strip() != "READY":
        return
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw = ROOT / "raw_measurements"
    raw.mkdir(exist_ok=True)
    log = raw / f"idle_{stamp}.log"
    print("Recording for about 5 minutes. Leave the phone untouched.", flush=True)
    with log.open("x", encoding="utf-8") as out:
        with subprocess.Popen(cmd+["shell", "-T", "sh", "-c", quoted],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            try:
                for line in proc.stdout:
                    line = line.strip()
                    out.write(line+"\n")
                    out.flush()
                    if line.startswith(("CHECK ", "STOP ")):
                        print(line, flush=True)
            except BaseException:
                proc.kill()
                raise
    if proc.returncode:
        raise ValueError(f"Capture failed. See {log.name} for details.")
    finalize(log, target, metadata)
    print("Review sensor units and run conditions before calculating watts.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))

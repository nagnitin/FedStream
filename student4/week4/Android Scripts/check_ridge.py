"""Compile a small Android DEX, run on the connected Realme, compare with NumPy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
SDK = Path(os.environ.get("ANDROID_HOME", r"D:\Android\Sdk"))
ADB = SDK / "platform-tools/adb.exe"
JDK = SDK.parent / "fedstream-jdk17"
URL = "https://aka.ms/download-jdk/microsoft-jdk-17-windows-x64.zip"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_jdk(install):
    homes = list(JDK.glob("jdk-*"))
    if os.environ.get("JAVA_HOME"):
        homes.append(Path(os.environ["JAVA_HOME"]))
    if shutil.which("javac"):
        homes.append(Path(shutil.which("javac")).parent.parent)
    for home in homes:
        if (home / "bin/javac.exe").is_file() and (home / "jmods/java.base.jmod").is_file():
            return home
    if not install:
        raise SystemExit("No full JDK found. Use --install-jdk to install Microsoft OpenJDK 17.")
    print("Downloading portable Microsoft OpenJDK 17 to", JDK, flush=True)
    with tempfile.TemporaryDirectory(dir=SDK.parent) as tmp:
        archive = Path(tmp) / "jdk.zip"
        with urlopen(URL + ".sha256sum.txt", timeout=60) as r:
            expected = r.read().decode("utf-8-sig").strip().split()[0].lower()
        with urlopen(URL, timeout=120) as r, archive.open("wb") as out:
            shutil.copyfileobj(r, out)
        if not re.fullmatch("[0-9a-f]{64}", expected) or sha(archive) != expected:
            raise SystemExit("JDK checksum mismatch. Installation stopped.")
        with zipfile.ZipFile(archive) as z:
            z.extractall(Path(tmp) / "unpacked")
        root, = (Path(tmp) / "unpacked").glob("*/bin/javac.exe")
        JDK.mkdir(exist_ok=True)
        home = root.parent.parent
        home.rename(JDK / home.name)
    return find_jdk(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--install-jdk", action="store_true")
    parser.add_argument("--personal", action="store_true", help="Check summary, solve, personalization and blending")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    jar = SDK / "platforms/android-36/android.jar"
    d8 = SDK / "build-tools/36.0.0/lib/d8.jar"
    inputs = HERE / "reference/inputs.json"
    reference = json.loads((HERE / "reference/python_reference.json").read_bytes())
    if sha(inputs) != reference["inputs_sha256"]:
        raise SystemExit("Inputs differ from the Python reference.")
    data = json.loads(inputs.read_bytes())
    x = np.array(data["rows"])[:, :10]
    expected = np.maximum(0, np.column_stack((x, np.ones(len(x)))) @ data["weights"])
    np.testing.assert_allclose(expected[0], reference["outputs"]["ridge"], atol=1e-10, rtol=1e-10)
    names = ["RidgeCheck"]
    if args.personal:
        names.append("PersonalCheck")
        ref = reference["outputs"]
        personal = np.maximum(0, np.column_stack((x, np.ones(len(x)))) @ ref["solve"])
        np.testing.assert_allclose(personal[0], ref["personalized"], atol=1e-10, rtol=1e-10)
        targets = {key: np.asarray(ref[key]) for key in ("summary", "solve", "blend")}
        targets["personalized"] = personal
    for path in (jar, d8, ADB):
        if not path.is_file():
            raise SystemExit(f"Missing {path}")
    home = find_jdk(args.install_jdk)
    javac = home / "bin/javac.exe"
    java = home / "bin/java.exe"
    subprocess.run([javac, "-version"], check=True, timeout=30)

    def adb(*parts):
        return subprocess.check_output([ADB, "-e", *parts], text=True, timeout=60).strip()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dex = root / "ridge.jar"
        subprocess.run([javac, "--release", "8", "-cp", jar, "-d", root,
                        *[HERE / (name+".java") for name in names]], check=True, timeout=60)
        subprocess.run([java, "-cp", d8, "com.android.tools.r8.D8", "--min-api", "26",
                        "--lib", jar, "--output", dex,
                        *[root / "fedstream" / (name+".class") for name in names]],
                       check=True, timeout=90)
        if args.build_only:
            print("DEX build passed. No phone execution.")
            return
        print("Android DEX built. Checking wireless ADB.", flush=True)
        if adb("shell", "getprop", "ro.product.model") != "RMX3999":
            raise SystemExit("Expected the Realme RMX3999.")
        remote = adb("shell", "mktemp -d /data/local/tmp/fedridge.XXXXXXXX")
        if not re.fullmatch(r"/data/local/tmp/fedridge\.[a-zA-Z0-9]+", remote):
            raise SystemExit("Unexpected temporary path")
        try:
            adb("push", str(dex), remote + "/ridge.jar")
            adb("push", str(inputs), remote + "/inputs.json")
            adb("shell", f"chmod 444 {remote}/ridge.jar")
            raw = adb("shell", f"CLASSPATH={remote}/ridge.jar app_process /system/bin "
                      f"fedstream.{names[-1]} {remote}/inputs.json")
            result = json.loads(raw.splitlines()[-1])
        finally:
            adb("shell", f"rm -f {remote}/ridge.jar {remote}/inputs.json && rmdir {remote}")
    if args.personal:
        if result["model"] != "RMX3999" or result["api"] != 36:
            raise SystemExit("Unexpected device or API level")
        checks = {}
        for key, expected_array in targets.items():
            actual = np.asarray(result[key], dtype=float)
            if actual.shape != expected_array.shape or not np.isfinite(actual).all():
                raise SystemExit(f"Invalid phone output for {key}")
            checks[key] = dict(values=int(actual.size),
                               max_abs_error=float(np.abs(actual-expected_array).max()),
                               passed=bool(np.allclose(actual, expected_array, atol=1e-10, rtol=1e-10)))
        report = dict(model=result["model"], api=result["api"], recording=data["recording"],
                      windows=len(x), inputs_sha256=sha(inputs), atol=1e-10, rtol=1e-10,
                      sources={n:sha(HERE/(n+".java")) for n in names}, checks=checks,
                      passed=all(c["passed"] for c in checks.values()))
        print(json.dumps(report, indent=2))
        out = HERE.parent / "results"
        out.mkdir(exist_ok=True)
        (out / "personal_verification.json").write_text(json.dumps(report, indent=2)+"\n")
        if not report["passed"]:
            raise SystemExit("Numerical mismatch. Do not benchmark.")
        return
    actual = np.asarray(result["predictions"], dtype=float)
    if result["model"] != "RMX3999" or actual.shape != expected.shape or not np.isfinite(actual).all():
        raise SystemExit("Device or prediction validation failed.")
    report = dict(method="ridge", model=result["model"], api=result["api"],
                  recording=data["recording"], windows=len(x), horizons=5,
                  inputs_sha256=sha(inputs), source_sha256=sha(HERE / "RidgeCheck.java"),
                  max_abs_error=float(np.abs(expected-actual).max()), atol=1e-10, rtol=1e-10,
                  passed=bool(np.allclose(expected, actual, atol=1e-10, rtol=1e-10)))
    print(json.dumps(report, indent=2))
    out = HERE.parent / "results"
    out.mkdir(exist_ok=True)
    (out / "ridge_verification.json").write_text(json.dumps(report, indent=2)+"\n")
    if not report["passed"]:
        raise SystemExit("Numerical mismatch. Do not benchmark.")


if __name__ == "__main__":
    main()

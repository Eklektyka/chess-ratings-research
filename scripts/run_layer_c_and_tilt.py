"""Wrapper: run Layer C on a given month, then run tilt gate."""
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent

month = sys.argv[1] if len(sys.argv) > 1 else "2016-03"

print(f"=== Running Layer C for {month} ===", flush=True)
r1 = subprocess.run(
    [sys.executable, "-u", "-I", str(SCRIPTS / "layer_c_lichess.py"), month],
    stdout=sys.stdout, stderr=sys.stderr,
)
if r1.returncode != 0:
    print(f"Layer C failed with code {r1.returncode}", flush=True)
    sys.exit(r1.returncode)

print(f"\n=== Running Tilt Gate ===", flush=True)
r2 = subprocess.run(
    [sys.executable, "-u", "-I", str(SCRIPTS / "tilt_gate.py")],
    stdout=sys.stdout, stderr=sys.stderr,
)
sys.exit(r2.returncode)

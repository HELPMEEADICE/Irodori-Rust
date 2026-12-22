"""Test one private native server, with no inherited Python/CUDA toolkit PATH."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import requests

p = argparse.ArgumentParser()
p.add_argument("--exe", type=Path, default=Path("dist/irodori-both/irodori.exe"))
p.add_argument("--backend", choices=["cuda", "vulkan"], required=True)
p.add_argument("--decoder-math", choices=["auto", "fp32", "tf32", "fp16_acc32"])
p.add_argument("--matrix", action="store_true")
p.add_argument("--sm89-rf", action="store_true", help="opt into the SM89 reference schedule in the isolated server")
p.add_argument("--repeat", type=int, default=3)
p.add_argument("--warmup", type=int, default=1)
p.add_argument("--source", default="golden/fp32/audio.wav")
p.add_argument("--models", type=Path, help="read-only model directory outside the package")
p.add_argument("--out", type=Path, help="new directory for the HTTP case matrix")
args = p.parse_args()
env = os.environ.copy()
env["PATH"] = os.pathsep.join([os.path.join(env["WINDIR"], "System32"), env["WINDIR"]])
for key in list(env):
    if key.startswith(("IRO", "CUDA", "VK_", "VULKAN")):
        del env[key]
if args.sm89_rf:
    if args.backend != "cuda":
        p.error("--sm89-rf requires CUDA")
    env["IRO_CUDA_SM89_RF"] = "1"
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    address = "127.0.0.1:%d" % s.getsockname()[1]
url = "http://" + address
exe = args.exe.resolve()
client = requests.Session()
client.trust_env = False
cmd = [exe, "serve", "--backend", args.backend, "--bind", address]
if args.decoder_math:
    cmd.extend(["--decoder-math", args.decoder_math])
if args.models:
    cmd.extend(["--models", args.models.resolve(strict=True)])
if args.matrix and args.out and args.out.exists():
    p.error("--out must be a new directory")
proc = subprocess.Popen(cmd, env=env, cwd=exe.parent)
try:
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError("Server terminated unexpectedly")
        try:
            health = client.get(url + "/healthz", timeout=2).json()
            assert health["backend"] == args.backend
            expected = args.decoder_math or "auto"
            if expected == "auto":
                if health.get("decoder_fp16_ready"):
                    expected = "fp16_acc32"
                else:
                    expected = "tf32" if args.backend == "cuda" and health.get("decoder_tf32_supported") else "fp32"
            assert health.get("codec_math", "fp32") == expected
            if expected == "fp16_acc32":
                assert health["decoder_tf32_scope"] == "off"
            print("decoder math", expected)
            break
        except requests.ConnectionError:
            time.sleep(0.25)
    else:
        raise TimeoutError("Startup timeout")
    def run(script, *options):
        subprocess.run([sys.executable, "-B", Path(__file__).with_name(script),
                        "--url", url, *options], check=True)
    run("check.py", "--repeat", str(args.repeat), "--warmup", str(args.warmup))
    snapshot = client.get(url + "/monitor", timeout=3).json()
    if args.sm89_rf:
        assert snapshot["last"]["reference_schedule"] is True
        if expected == "tf32":
            assert snapshot["last"]["decoder_tf32_scope"] == "all"
    assert snapshot["history"][-1]["id"] == snapshot["jobs_finished"]
    assert snapshot["history"][-1]["samples"] == snapshot["last"]["samples"]
    cursor = {"session": snapshot["session"], "since": snapshot["jobs_finished"]}
    assert client.get(url + "/monitor", params=cursor, timeout=3).json()["history"] == []
    assert client.post(url + "/monitor", timeout=3).status_code == 405
    if args.matrix:
        run("cases.py", "--source", args.source, "--out", args.out or "golden/api-" + args.backend)
finally:
    if proc.poll() is None:
        client.post(url + "/control", json={"command": "exit"}, timeout=10).raise_for_status()
        assert proc.wait(timeout=30) == 0
print("Server shutdown OK")

# Two snapshots on the inherited pipes, then EOF must stop the owned service.
ipc_cmd = cmd + ["--monitor-ipc"]
ipc_cmd[ipc_cmd.index("--bind") + 1] = "127.0.0.1:0"
ipc = subprocess.run(ipc_cmd, cwd=exe.parent, env=env, input=b"{}\n{}\n",
                     stdout=subprocess.PIPE, timeout=60, check=True)
first, second = map(json.loads, ipc.stdout.splitlines())
assert first["session"] == second["session"]
assert first["listen"].startswith("127.0.0.1:") and not first["listen"].endswith(":0")
assert first["backend"] == args.backend and second["history"] == []
print("IPC snapshots and EOF shutdown OK")

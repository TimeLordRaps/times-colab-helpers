"""Install and check the RL experiment in its own reusable environment.

The existing consumer/release environment is untouched. GPU setup reuses the
separately hashed native-kernel recovery rather than a fragile wheel HEAD probe.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from release_tools.setup_extensions import installation_environment, prepare_venv, run_step

TORCH_VERSION = "2.14.1"
VISION_VERSION = "0.29.1"
ACORN_VERSION = "8.15.0"


def setup(environment_dir, *, backend="cu130", with_system_deps=False):
    folder = Path(environment_dir).expanduser().absolute()
    output = folder.parent / "rlvr_setup_logs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    receipt = {"schema": "rl43d-rlvr-setup.v1", "status": "running", "torch_backend": backend,
               "gpu_training_verified": False, "model_loaded": False, "output": str(output)}
    env = installation_environment(os.environ)
    env.update(PIP_INDEX_URL="https://pypi.org/simple", PIP_PROGRESS_BAR="off",
               PLAYWRIGHT_BROWSERS_PATH=str(folder / "browser"), PLAYWRIGHT_SKIP_BROWSER_GC="1")
    try:
        python = prepare_venv(folder, environment=env, output=output, name="rlvr", receipt=receipt)
        pip = [str(python), "-m", "pip", "--require-virtualenv", "install", "--retries", "2", "--timeout", "60"]
        run_step("rlvr_torch", pip + ["--index-url", "https://download.pytorch.org/whl/" + backend,
                 "torch==" + TORCH_VERSION, "torchvision==" + VISION_VERSION], environment=env, output=output, timeout=1800)
        # html5validator ships the actual Nu checker in its source distribution.
        # Requiring binary wheels for this one dependency would reject a valid install.
        run_step("rlvr_dependencies", pip + ["-r", str(ROOT / "release_tools/requirements-rlvr.txt")],
                 environment=env, output=output, timeout=1800)
        if not shutil.which("java") or not shutil.which("node") or not shutil.which("npm"):
            if not with_system_deps or not shutil.which("apt-get"):
                raise RuntimeError("Java, Node.js and npm are required. Use --with-system-deps on Colab/Linux.")
            run_step("rlvr_system_index", ["apt-get", "update", "-qq"], environment=env, output=output, timeout=300)
            run_step("rlvr_system_tools", ["apt-get", "install", "-y", "openjdk-17-jre-headless", "nodejs", "npm"],
                     environment=env, output=output, timeout=600)
        tools_dir = folder / "validator_tools"
        run_step("rlvr_js_parser", [shutil.which("npm"), "install", "--prefix", str(tools_dir),
                 "--ignore-scripts", "--no-audit", "--no-fund", "acorn@" + ACORN_VERSION],
                 environment=env, output=output, timeout=300)
        env["PYTHONPATH"] = str(ROOT)
        browser = [str(python), "-m", "harness.browser_setup", "--cache-dir", str(folder / "browser")]
        if with_system_deps:
            browser.append("--with-system-deps")
        run_step("rlvr_chromium", browser, environment=env, output=output, timeout=900)
        if backend != "cpu":
            # Original recovery source is byte-preserved; its numerical CUDA
            # forward/backward probe must pass, including on a reused environment.
            run_step("rlvr_native_kernel", [str(python), str(ROOT / "release_tools/native_kernel_recovery.py"),
                     "--cache", str(folder / "kernel_cache"), "--logs", str(output / "kernels")],
                     environment=env, output=output, timeout=1800)
        run_step("rlvr_dependency_check", [str(python), "-m", "pip", "check"], environment=env, output=output, timeout=120)
        probe = r'''
import hashlib, importlib.metadata as m, json, pathlib, subprocess, sys
import html5validator, torch
folder=pathlib.Path(sys.argv[1])
root=pathlib.Path(html5validator.__file__).parent
jars=list(root.rglob('vnu.jar')) + list((root.parent/'vnujar').glob('vnu.jar'))
if len(jars)!=1: raise RuntimeError('The actual Nu HTML validator jar is missing or ambiguous.')
jar=jars[0]
assert hashlib.sha256(jar.read_bytes()).hexdigest()=='8369c533e79495a78b2ec5b5378c07213dc2cb87b21159ab4850d0ed97a09f79', 'Nu validator bytes differ'
probe=subprocess.run(['java','-jar',str(jar),'--version'],capture_output=True,text=True,timeout=30,check=True)
acorn=folder/'validator_tools/node_modules/acorn'
assert hashlib.sha256((acorn/'dist/acorn.js').read_bytes()).hexdigest()=='fdb08546776ec6228b03e8d02b40d4ab3255bae5f401adba7ff5dad927ac5c9c', 'Acorn parser bytes differ'
js=subprocess.run(['node','-e','const a=require(process.argv[1]);a.parse("const x=1",{ecmaVersion:"latest"});console.log(a.version)',str(acorn)],capture_output=True,text=True,timeout=30,check=True)
assert js.stdout.strip()=='8.15.0'
result={'python':sys.executable,'prefix':sys.prefix,'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),
'vnu_jar':str(jar),'vnu_sha256':hashlib.sha256(jar.read_bytes()).hexdigest(),'vnu_version':probe.stdout.strip() or probe.stderr.strip(),
'acorn_module':str(acorn),'acorn_version':js.stdout.strip(),'browser_path':str(folder/'browser'),
'packages':{x:m.version(x) for x in ['torch','torchvision','transformers','bitsandbytes','fla-core','playwright','pillow','html5validator']}}
print(json.dumps(result))
'''
        run_step("rlvr_tools_verified", [str(python), "-c", probe, str(folder)], environment=env, output=output, timeout=120)
        receipt["runtime"] = json.loads((output / "rlvr_tools_verified.log").read_text().splitlines()[-1])
        env["PYTHONPATH"] = str(ROOT)
        run_step("rlvr_browser_smoke", [str(python), str(ROOT / "run_harness.py"), "smoke", "--output", str(output / "render_smoke")],
                 environment=env, output=output, timeout=180)
        freeze = subprocess.run([str(python), "-m", "pip", "freeze"], env=env, text=True, capture_output=True, check=True, timeout=60)
        (output / "installed.txt").write_text(freeze.stdout)
        receipt.update(status="ready", python=str(python), native_cuda_probe_performed=backend != "cpu",
                       dependency_consistency_verified=True, actual_cpu_render_verified=True)
        return receipt
    finally:
        (output / "setup.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if receipt["status"] == "ready":
            (folder / "rlvr_setup_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--torch-backend", choices=("cu130", "cpu"), default="cu130")
    parser.add_argument("--with-system-deps", action="store_true")
    args = parser.parse_args(argv)
    result = setup(args.environment, backend=args.torch_backend, with_system_deps=args.with_system_deps)
    print("[rlvr setup] READY — " + result["python"], flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Launch a LossLab experiment on a Hyperstack VM from this checkout."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BASE_URL = "https://infrahub-api.nexgencloud.com/v1"
DEFAULT_IMAGE = "Ubuntu Server 22.04 LTS R535 CUDA 12.2"
DEFAULT_FLAVOR = "n3-H100x1"
DEFAULT_COMMAND = "pixi run -e cuda12 python scripts/train.py --model-size nano --use-synthetic --total-steps 200 --device gpu --dtype bfloat16"
DEFAULT_FORWARD_ENV = ("WANDB_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
DEFAULT_EXCLUDES = (
    ".git/",
    ".pixi/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "__pycache__/",
    "data/",
    "checkpoints/",
    "outputs/",
    "results/",
)


def _api_key() -> str:
    key = os.environ.get("HYPERSTACK_API_KEY")
    if not key:
        raise SystemExit("HYPERSTACK_API_KEY is required.")
    return key


def _request(method: str, path: str, *, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        import requests

        response = requests.request(
            method,
            f"{BASE_URL}{path}",
            headers={"api_key": _api_key(), "Content-Type": "application/json"},
            json=payload,
            timeout=60,
        )
    except ImportError as e:
        raise RuntimeError("requests is required; run through Pixi or install project deps.") from e
    except Exception as e:
        raise RuntimeError(f"Hyperstack request failed: {e}") from e
    try:
        data = response.json()
    except ValueError:
        data = {"message": response.text}
    if response.status_code >= 400 or data.get("status") is False:
        raise RuntimeError(f"Hyperstack API error {response.status_code}: {json.dumps(data)}")
    return data


def _extract_instance(data: dict[str, Any]) -> dict[str, Any]:
    if "instance" in data and isinstance(data["instance"], dict):
        return data["instance"]
    instances = data.get("instances")
    if isinstance(instances, list) and instances:
        return instances[0]
    return data


def _ssh_base(args: argparse.Namespace, host: str) -> list[str]:
    return [
        "ssh",
        "-i",
        str(Path(args.ssh_key).expanduser()),
        "-p",
        str(args.ssh_port),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        f"{args.ssh_user}@{host}",
    ]


def _run(cmd: list[str], *, dry_run: bool = False) -> None:
    print("+ " + " ".join(shlex.quote(part) for part in cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def _run_ssh(args: argparse.Namespace, host: str, script: str, *, dry_run: bool = False) -> None:
    _run([*_ssh_base(args, host), "bash", "-lc", script], dry_run=dry_run)


def _cloud_init() -> str:
    return """#cloud-config
package_update: true
packages:
  - build-essential
  - curl
  - git
  - rsync
  - tmux
runcmd:
  - [ bash, -lc, "curl -fsSL https://pixi.sh/install.sh | bash || true" ]
"""


def _vm_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "name": args.name,
        "environment_name": args.environment,
        "image_name": args.image,
        "flavor_name": args.flavor,
        "key_name": args.key_name,
        "count": 1,
        "assign_floating_ip": True,
        "enable_port_randomization": False,
        "user_data": _cloud_init(),
        "security_rules": [
            {
                "direction": "ingress",
                "protocol": "tcp",
                "port_range_min": args.ssh_port,
                "port_range_max": args.ssh_port,
                "ethertype": "IPv4",
                "remote_ip_prefix": args.ssh_cidr,
            }
        ],
    }


def _wait_for_vm(vm_id: int, timeout_s: int, poll_s: int) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last: dict[str, Any] = {}
    while time.time() < deadline:
        last = _extract_instance(_request("GET", f"/core/virtual-machines/{vm_id}"))
        status = last.get("status")
        floating_ip = last.get("floating_ip")
        print(f"vm {vm_id}: status={status} floating_ip={floating_ip}")
        if status == "ACTIVE" and floating_ip:
            return last
        time.sleep(poll_s)
    raise TimeoutError(f"VM {vm_id} did not become ACTIVE before timeout. Last state: {last}")


def _wait_for_ssh(args: argparse.Namespace, host: str) -> None:
    deadline = time.time() + args.ssh_timeout
    while time.time() < deadline:
        result = subprocess.run(
            [*_ssh_base(args, host), "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            return
        print(f"waiting for ssh on {host}:{args.ssh_port}")
        time.sleep(10)
    raise TimeoutError(f"SSH did not become ready on {host}:{args.ssh_port}")


def _sync_repo(args: argparse.Namespace, host: str) -> None:
    repo = Path(args.repo).resolve()
    remote = args.remote_dir.rstrip("/") + "/"
    ssh_transport = " ".join(
        shlex.quote(part)
        for part in [
            "ssh",
            "-i",
            str(Path(args.ssh_key).expanduser()),
            "-p",
            str(args.ssh_port),
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
    )
    cmd = ["rsync", "-az", "--delete"]
    for pattern in args.exclude:
        cmd.extend(["--exclude", pattern])
    cmd.extend(["-e", ssh_transport, f"{repo}/", f"{args.ssh_user}@{host}:{remote}"])
    _run(cmd)


def _env_exports(args: argparse.Namespace) -> str:
    keys = [key for raw in args.forward_env for key in raw.split(",") if key]
    lines = []
    for key in dict.fromkeys(keys):
        value = os.environ.get(key)
        if value:
            lines.append(f"export {key}={shlex.quote(value)}")
    return "\n".join(lines)


def _start_experiment(args: argparse.Namespace, host: str) -> None:
    session = args.session or args.name.replace(".", "-").replace("_", "-")
    run_dir = f"{args.remote_dir.rstrip('/')}/runs/hyperstack/{session}"
    pixi = "$HOME/.pixi/bin/pixi"
    launch_script = f"""set -euo pipefail
cloud-init status --wait || true
if ! command -v rsync >/dev/null; then sudo apt-get update && sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y rsync; fi
mkdir -p {shlex.quote(args.remote_dir)} {shlex.quote(run_dir)}
cat > {shlex.quote(run_dir)}/launch.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
{_env_exports(args)}
cd {shlex.quote(args.remote_dir)}
if [ ! -x "$HOME/.pixi/bin/pixi" ]; then
  curl -fsSL https://pixi.sh/install.sh | bash
fi
{pixi} install -e cuda12
{args.command}
EOF
chmod +x {shlex.quote(run_dir)}/launch.sh
tmux has-session -t {shlex.quote(session)} 2>/dev/null && tmux kill-session -t {shlex.quote(session)}
tmux new-session -d -s {shlex.quote(session)} "bash {shlex.quote(run_dir)}/launch.sh 2>&1 | tee -a {shlex.quote(run_dir)}/run.log"
echo "started tmux session: {session}"
echo "log: {run_dir}/run.log"
"""
    _run_ssh(args, host, launch_script)


def launch(args: argparse.Namespace) -> None:
    payload = _vm_payload(args)
    if args.dry_run:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    created = _request("POST", "/core/virtual-machines", payload=payload)
    instance = _extract_instance(created)
    vm_id = int(instance["id"])
    print(f"created vm {vm_id}: {instance.get('name')}")

    instance = _wait_for_vm(vm_id, args.vm_timeout, args.poll_interval)
    host = str(instance["floating_ip"])
    _wait_for_ssh(args, host)
    _run_ssh(args, host, "cloud-init status --wait || true")
    _run_ssh(args, host, f"mkdir -p {shlex.quote(args.remote_dir)}")
    _sync_repo(args, host)
    _start_experiment(args, host)

    session = args.session or args.name.replace(".", "-").replace("_", "-")
    print(
        json.dumps(
            {
                "vm_id": vm_id,
                "name": instance.get("name"),
                "floating_ip": host,
                "ssh": f"ssh -i {args.ssh_key} -p {args.ssh_port} {args.ssh_user}@{host}",
                "tmux": f"tmux attach -t {session}",
                "remote_dir": args.remote_dir,
            },
            indent=2,
        )
    )


def status(args: argparse.Namespace) -> None:
    print(json.dumps(_request("GET", f"/core/virtual-machines/{args.vm_id}"), indent=2))


def hibernate(args: argparse.Namespace) -> None:
    retain = "?retain_ip=true" if args.retain_ip else ""
    print(json.dumps(_request("GET", f"/core/virtual-machines/{args.vm_id}/hibernate{retain}"), indent=2))


def delete(args: argparse.Namespace) -> None:
    print(json.dumps(_request("DELETE", f"/core/virtual-machines/{args.vm_id}"), indent=2))


def _add_common_remote_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ssh-key", default="~/.ssh/id_ed25519")
    parser.add_argument("--ssh-user", default="ubuntu")
    parser.add_argument("--ssh-port", type=int, default=22)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)

    launch_parser = sub.add_parser("launch", help="Create a VM, sync this repo, and start a run.")
    launch_parser.set_defaults(func=launch)
    launch_parser.add_argument("--name", required=True)
    launch_parser.add_argument("--environment", required=True)
    launch_parser.add_argument("--key-name", required=True)
    launch_parser.add_argument("--flavor", default=DEFAULT_FLAVOR)
    launch_parser.add_argument("--image", default=DEFAULT_IMAGE)
    launch_parser.add_argument("--ssh-cidr", default="0.0.0.0/0")
    launch_parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    launch_parser.add_argument("--remote-dir", default="/home/ubuntu/losslab")
    launch_parser.add_argument("--command", default=DEFAULT_COMMAND)
    launch_parser.add_argument("--session", default=None)
    launch_parser.add_argument("--forward-env", action="append", default=list(DEFAULT_FORWARD_ENV))
    launch_parser.add_argument("--exclude", action="append", default=list(DEFAULT_EXCLUDES))
    launch_parser.add_argument("--vm-timeout", type=int, default=45 * 60)
    launch_parser.add_argument("--ssh-timeout", type=int, default=10 * 60)
    launch_parser.add_argument("--poll-interval", type=int, default=15)
    launch_parser.add_argument("--dry-run", action="store_true")
    _add_common_remote_args(launch_parser)

    status_parser = sub.add_parser("status", help="Fetch VM details.")
    status_parser.set_defaults(func=status)
    status_parser.add_argument("vm_id", type=int)

    hibernate_parser = sub.add_parser("hibernate", help="Hibernate an active VM.")
    hibernate_parser.set_defaults(func=hibernate)
    hibernate_parser.add_argument("vm_id", type=int)
    hibernate_parser.add_argument("--retain-ip", action="store_true")

    delete_parser = sub.add_parser("delete", help="Permanently delete a VM.")
    delete_parser.set_defaults(func=delete)
    delete_parser.add_argument("vm_id", type=int)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except (RuntimeError, subprocess.CalledProcessError, TimeoutError) as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(1) from e


if __name__ == "__main__":
    main()

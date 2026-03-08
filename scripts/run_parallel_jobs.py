#!/usr/bin/env python3
import argparse
import os
import shlex
import subprocess
import time

def parse_args():
    p = argparse.ArgumentParser(
        description="Run a list of commands in parallel over multiple GPUs."
    )
    p.add_argument(
        "--cmd_file",
        type=str,
        required=True,
        help="Path to a text file with one command per line.",
    )
    p.add_argument(
        "--gpu_ids",
        type=int,
        nargs="+",
        required=True,
        help="List of GPU IDs to use, e.g. --gpu_ids 0 1 2 3",
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=1.0,
        help="Polling interval (seconds) to check for finished jobs.",
    )
    return p.parse_args()


def load_commands(path):
    cmds = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cmds.append(line)
    return cmds


def main():
    args = parse_args()
    commands = load_commands(args.cmd_file)
    gpu_ids = args.gpu_ids

    if not commands:
        print("No commands found in cmd_file.")
        return

    print(f"Loaded {len(commands)} commands.")
    print(f"Using GPUs: {gpu_ids}")

    # Active processes: list of dicts with {proc, gpu_id, cmd}
    active = []
    next_cmd_idx = 0
    next_gpu_idx = 0

    def start_job(cmd, gpu_id):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"\n[LAUNCH] GPU {gpu_id}: {cmd}")
        # Use shlex.split to handle quoted args properly
        proc = subprocess.Popen(shlex.split(cmd), env=env)
        return {"proc": proc, "gpu_id": gpu_id, "cmd": cmd}

    # Launch initial batch
    while next_cmd_idx < len(commands) and len(active) < len(gpu_ids):
        cmd = commands[next_cmd_idx]
        gpu_id = gpu_ids[next_gpu_idx % len(gpu_ids)]
        job = start_job(cmd, gpu_id)
        active.append(job)
        next_cmd_idx += 1
        next_gpu_idx += 1

    # Main loop: whenever a job finishes, start a new one (if any left)
    while active:
        # Check which jobs finished
        still_active = []
        for job in active:
            proc = job["proc"]
            ret = proc.poll()
            if ret is None:
                # still running
                still_active.append(job)
            else:
                print(f"\n[FINISHED] GPU {job['gpu_id']} (exit code {ret}): {job['cmd']}")
        active = still_active

        # Launch new jobs if we have free "slots"
        while next_cmd_idx < len(commands) and len(active) < len(gpu_ids):
            cmd = commands[next_cmd_idx]
            gpu_id = gpu_ids[next_gpu_idx % len(gpu_ids)]
            job = start_job(cmd, gpu_id)
            active.append(job)
            next_cmd_idx += 1
            next_gpu_idx += 1

        if active:
            time.sleep(args.sleep)

    print("\nAll commands finished.")


if __name__ == "__main__":
    main()

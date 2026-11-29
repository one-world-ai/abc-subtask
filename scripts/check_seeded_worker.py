"""Exercise a real OpenWAM ABC worker with one state-holding action and no start files."""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np


def check(task, abc_repo, learner, evaluation, first_seed, log, open_grippers=False):
    """Drive the worker on its local learner socket and record observations and the terminal reply."""
    with tempfile.TemporaryDirectory() as scratch, log.open("w") as output:
        sock = str(Path(scratch) / "worker")
        with Listener(sock, family="AF_UNIX") as listener:
            listener._listener._socket.settimeout(0.5)
            command = [
                sys.executable,
                str(learner / "cld2/suite/worker_shim.py"),
                str(learner / "openwam_rl/env_worker.py"),
                "--task",
                task,
                "--worker",
                "0",
                "--socket",
                sock,
                "--world-base",
                "1000",
                "--world-stride",
                "1",
                "--run-seed",
                str(first_seed - 1000),
                "--budget",
                "128" if open_grippers else "1",
                "--execute",
                "32" if open_grippers else "1",
                "--camera-backend",
                "mujoco",
            ]
            env = dict(
                os.environ,
                ABC_REPO=str(abc_repo),
                SIM_EVAL_HOME=str(evaluation / "sim_eval"),
                OWRL_START_MIX="",
                OWRL_REWARD="sparse",
                OWRL_SCORE="success",
                OWRL_SUCCESS="verified",
                OWRL_CURRIC_P="0",
                OWRL_POOL="",
                OWRL_STAGE_W="0",
                OPENBLAS_NUM_THREADS="1",
            )
            child = subprocess.Popen(
                command, env=env, stdout=output, stderr=subprocess.STDOUT
            )
            end = time.monotonic() + 150
            try:
                while True:
                    if child.poll() is not None or time.monotonic() > end:
                        raise RuntimeError(f"worker did not connect, see {log}")
                    try:
                        connection = listener.accept()
                        break
                    except socket.timeout:
                        continue
                with connection:
                    if not connection.poll(110):
                        raise RuntimeError("worker did not produce a fresh observation")
                    first = connection.recv()
                    cameras = {
                        name: list(np.shape(frame))
                        for name, frame in first["images"].items()
                    }
                    action = np.tile(np.asarray(first["state"]), (32, 1))
                    if open_grippers:
                        action[:, [9, 19]] = 1
                    for _ in range(4 if open_grippers else 1):
                        connection.send({"actions": action})
                        if not connection.poll(110):
                            raise RuntimeError(
                                "worker did not respond to the action chunk"
                            )
                        done = connection.recv()
                        if done["done"]:
                            break
                    connection.send({"cmd": "stop"})
                    if child.wait(timeout=15):
                        raise RuntimeError(f"worker exited unsuccessfully, see {log}")
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            return dict(
                task=task,
                prompt=first["prompt"],
                state_dim=len(first["state"]),
                images=cameras,
                fresh_reward=first["reward"],
                done=done["done"],
                reward=done["reward"],
                verified_success=done["info"].get("success_verified"),
                sim_error=done["info"].get("sim_error"),
                actual_seed=done["info"].get("world_seed"),
                passed=bool(
                    first["reward"] == 0
                    and bool(first["prompt"])
                    and cameras
                    == dict.fromkeys(("top", "left", "right"), [480, 640, 3])
                    and done["done"]
                    and done["reward"] == float(bool(done["info"].get("success_verified")))
                    and (
                        not open_grippers
                        or (
                            done["info"].get("success_verified")
                            and done["reward"] == 1.0
                        )
                    )
                    and not done["info"].get("sim_error")
                    and len(first["state"]) == 20
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--abc", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--learner", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--open-grippers",
        action="store_true",
        help="Verify that opening above a legitimate placement goal pays +1 on the worker.",
    )
    p.add_argument("--seed", type=int, default=529100)
    p.add_argument("tasks", nargs="+")
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for task in a.tasks:
        try:
            result = check(
                task,
                a.abc.resolve(),
                a.learner.resolve(),
                a.eval.resolve(),
                a.seed,
                a.output.parent / (task + ".log"),
                a.open_grippers,
            )
        except Exception as exc:
            result = dict(task=task, passed=False, error=str(exc))
        results.append(result)
        a.output.write_text(json.dumps(results, indent=2) + "\n")
        print(task, result.get("passed"), flush=True)

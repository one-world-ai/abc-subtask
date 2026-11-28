"""Probe the separately distributed 185k count-pick scorer in its own patched simulator."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json

import abc_sim
import mujoco
import numpy as np

from abc_sim.task_eval.bottles_starts import idle_action
from abc_sim.task_eval.stagekit import ObjectScene, set_object_pose

# Run this probe with the 185k simulator on PYTHONPATH. Load just the geometry-based
# grasp construction from this checkout so the original simulator owns its scorer.
source = Path(__file__).resolve().parents[3] / "abc_sim/task_eval/count_box_starts.py"
spec = spec_from_file_location("count_geometry_probe", source)
geometry = module_from_spec(spec)
spec.loader.exec_module(geometry)


def physical_probe(env, seed, mode):
    """Present a new physical hold, or a contact-free lift, to the original pick evaluator."""
    env.forget_arm_state()
    env.reset(seed=seed)
    env.evaluate_task()
    spec = env._task_evaluator.debug_spec()
    metadata = env._last_randomization.metadata
    names = [obj["name"] for obj in metadata["objects"]]
    scene = ObjectScene(env.model, [(n, env.model.joint(n+"_joint").id) for n in names])
    target = names.index(spec["target"])
    eligible = metadata["eligible_objects"]
    assert all(n in eligible for n in spec["accepted"])
    if mode == "wrong_object":
        distractors = [i for i,n in enumerate(names) if n not in spec["accepted"]]
        if not distractors:
            return "unavailable"
        target = distractors[0]
    arm = int(spec["arm"] == "right") ^ int(mode == "wrong_arm")
    data = env.data
    # This is a scorer fixture from the initial scene. The positive still requires actual
    # gravity, two physical contacts, the specified arm and a continuous 0.5-second hold.
    adr = scene.qpos_adr[target]
    xyz = data.qpos[adr:adr+3].copy()
    xyz[:2] = [0.47, -0.20 if arm else 0.20]
    xyz[2] += .10
    set_object_pose(env,scene,target,xyz,data.qpos[adr+3:adr+7].copy())
    if mode == "lift_no_contact":
        return "success" if env.evaluate_task().scalar_success() else "rejected"
    rng = np.random.default_rng(seed)
    name = metadata["objects"][target]
    base = data.body(("left" if arm == 0 else "right") + "_arm").xpos
    for _ in range(6):
        xyz = np.array([rng.uniform(.49, .59), (-1 if arm else 1) * rng.uniform(.13, .22), .96])
        inward = xyz[:2] - base[:2]
        inward /= np.linalg.norm(inward)
        _, why = geometry.pinch_count_object(env, scene, target, xyz, arm, name["shape"], inward, rng)
        if not why:
            action = idle_action(env)
            for _ in range(20):
                env.step(action, render_obs=False)
            return "success" if env.evaluate_task().scalar_success() else "rejected"
    return "unplanned"


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--first",type=int,default=639000)
    parser.add_argument("--seeds",type=int,default=20)
    args=parser.parse_args()
    env=abc_sim.make_env(task="count_into_opaque_box__pick",render_cameras=False)
    rows=[]
    try:
        for seed in range(args.first,args.first+args.seeds):
            row={"seed":seed}
            for mode in ("correct","wrong_object","wrong_arm","lift_no_contact"):
                row[mode]=physical_probe(env,seed,mode)
            rows.append(row);args.output.write_text(json.dumps(rows,indent=2))
    finally:
        env.close()

"""Present real fruit grasps to the original 185k pick scorer on its own simulator checkout."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import abc_sim
import numpy as np
from abc_sim.task_eval.bottles_starts import idle_action
from abc_sim.task_eval.stagekit import ObjectScene, set_object_pose


def load_grasp_builder():
    """Load only the geometry-based grasp fixture so the historical checkout owns scoring."""
    path = Path(__file__).resolve().parents[3] / "abc_sim/task_eval/stagekit/seeded_transfer.py"
    spec = spec_from_file_location("fruit_hold_fixture", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sample_hold


def probe(env, seed, mode, build_hold):
    """Test a gravity-loaded two-pad hold, or drop a raised target with neither jaw touching."""
    rng = np.random.default_rng(seed)
    outcomes = []
    for _ in range(8):
        env.forget_arm_state()
        env.reset(seed=seed)
        assert not env.evaluate_task().scalar_success()
        task = env._task_evaluator.debug_spec()
        meta = env._last_randomization.metadata
        names = [o["name"] for o in meta["objects"]]
        scene = ObjectScene(env.model, [(o["name"], env.model.joint(o["joint"]).id) for o in meta["objects"]])
        assert task["target"] == meta["target_object"]
        k = names.index(task["target"])
        if mode == "wrong_fruit":
            k = next(i for i, name in enumerate(names) if name not in task["accepted"])
        arm = int(task["arm"] == "right") ^ int(mode == "wrong_hand")
        if mode == "free_lift":
            adr = scene.qpos_adr[k]
            xyz = env.data.qpos[adr:adr+3].copy()
            xyz[2] += 0.12
            set_object_pose(env, scene, k, xyz, env.data.qpos[adr+3:adr+7].copy())
            assert not scene.contact_obs(env.data)["touched"][k]
        else:
            xyz = [rng.uniform(.48, .56), (-1 if arm else 1) * rng.uniform(.13, .23), .96]
            actual_arm, why = build_hold(env, SimpleNamespace(scene=scene), k, np.array(xyz), rng)
            assert actual_arm == arm
            if why:
                outcomes.append(why)
                continue
        action = idle_action(env)
        success = False
        for _ in range(20):
            env.step(action, render_obs=False)
            success |= env.evaluate_task().scalar_success()
        metrics = env.evaluate_task().metrics
        return dict(planned=True, success=bool(success), object=names[k], hand=("left","right")[arm],
                    wrong_object=bool(metrics.get("wrong_object_ever", False)),
                    wrong_arm=bool(metrics.get("wrong_arm_ever", False)))
    return dict(planned=False, success=False, reasons=outcomes)


def run(seed):
    """Run positive, wrong-fruit, wrong-arm and free-fall fixtures on an identical seeded scene."""
    build_hold = load_grasp_builder()
    with abc_sim.make_env(task="put_fruit_on_plate__pick", render_cameras=False) as env:
        return dict(seed=seed, **{m:probe(env, seed, m, build_hold)
                                for m in ("correct", "wrong_fruit", "wrong_hand", "free_lift")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,default=522000)
    parser.add_argument("--n",type=int,default=20)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(run, range(args.first,args.first+args.n)):
            print(json.dumps(row),flush=True)

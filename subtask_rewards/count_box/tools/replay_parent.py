"""Compare the original count evaluator with the one used by the stages on recorded sim_224 poses."""

import argparse
import json
from pathlib import Path
import subprocess
from types import ModuleType
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from abc_sim.task_eval.registry import make_task_evaluator


def compare(reference, episode, assets):
    """Rebuild the recorded scene and evaluate every pose under the same episode instruction."""
    metadata = json.loads((episode / "episode_metadata.json").read_text())
    randomization = json.loads((episode / metadata["randomization_file"]).read_text())
    xml = ET.parse(episode / metadata["scene_xml_file"])
    compiler = xml.find("compiler")
    compiler.set("meshdir", str(assets))
    compiler.set("texturedir", str(assets))
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
    current = make_task_evaluator(model, metadata["task_name"])
    old = reference.CountIntoOpaqueBoxEvaluator(model=model, spec=current.spec)
    poses = np.load(episode / "scene_qpos.npy", allow_pickle=False)
    if poses.shape != (metadata["num_steps"], model.nq):
        raise ValueError(f"Recorded poses do not match {episode.name}")
    for scorer in (old, current):
        scorer.configure_from_randomization(model, randomization)
    first = old.evaluate_qpos_batch(poses)
    last = current.evaluate_qpos_batch(poses)
    return {
        "episode": metadata["episode_id"], "frames": len(poses),
        "first_success": bool(last.success[0]), "ever_success": bool(last.success.any()),
        "old_final": bool(first.success[-1]), "new_final": bool(last.success[-1]),
        "changed_frame_verdicts": int(np.count_nonzero(first.success != last.success)),
        "changed_frame_scores": int(np.count_nonzero(first.reward != last.reward)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    archive = subprocess.check_output(
        ["git", "show", "f08df91:abc_sim/task_eval/count_box.py"], cwd=root, text=True,
    )
    reference = ModuleType("baseline_count_evaluator")
    exec(compile(archive, "f08df91/count_box.py", "exec"), reference.__dict__)
    assets = (root / "abc_sim/models/assets").resolve()
    rows = [compare(reference, episode, assets) for episode in sorted(args.episodes.glob("episode_*"))]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")

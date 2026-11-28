"""Measure variation in the count-stage generator without saving any simulator state."""

import argparse
from collections import Counter
import json
from pathlib import Path

import abc_sim
import numpy as np


def measure(stage, first, n):
    """Report realized physical variation in a consecutive seed range."""
    env = abc_sim.make_env(task=f"count_into_opaque_box__{stage}", render_cameras=False)
    shapes, kinds, counts = Counter(), Counter(), Counter()
    gaps, heights = [], []
    rejected = []
    try:
        for seed in range(first, first+n):
            try:
                env.reset(seed=seed)
            except abc_sim.RandomizationSamplingError:
                rejected.append(seed)
                continue
            ev = env.subtask
            obj = ev.meta["objects"][ev.target]
            shapes[obj["shape"]] += 1
            kinds[ev.meta["prompt_type"]] += 1
            counts[ev.meta["target_count"]] += 1
            delta = env.data.subtree_com[ev.scene.bodies[ev.target]] - ev.destination(env.data)
            gaps.append(float(np.linalg.norm(delta[:2])))
            heights.append(float(delta[2]))
    finally:
        env.close()
    return dict(stage=stage, first_seed=first, seeds=n, rejected=rejected, shapes=shapes,
                directive_types=kinds, goal_counts=counts, lateral_gap_m=[min(gaps), max(gaps)],
                height_above_opening_m=[min(heights), max(heights)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("carry","place"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=412000)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.stage,args.first,args.count), indent=2) + "\n")

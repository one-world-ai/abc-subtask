"""Render matched wide/wrist frame sheets of two failed drawer stages and a supported placement."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

import abc_sim
from subtask_rewards.seeded_transfer.rollouts import EpisodeOver, Unplanned, solve


def record(stage, seed):
    """Render a physical IK attempt at fixed control intervals until its first terminal decision."""
    frames = []
    with abc_sim.make_env(
        task="multi_drawer_search__" + stage, render_cameras=True
    ) as env:
        _, info = env.reset(seed=seed)
        ev = env.subtask
        who = info["arm"]
        if who < 0:
            who = int(env.data.subtree_com[ev.scene.bodies[ev.target], 1] < 0)
        wrist = ("left", "right")[who]
        n = 0

        def capture():
            obs = env.get_obs()["images"]
            images = [
                Image.fromarray(obs[key].transpose(1, 2, 0)).resize((200, 150))
                for key in ("top", wrist)
            ]
            frames.append((n, images))

        capture()
        original_step = env.step

        def observed_step(action, **kwargs):
            nonlocal n
            result = original_step(action, **kwargs)
            n += 1
            if n % 20 == 0:
                capture()
            if result[2] or result[3]:
                raise EpisodeOver
            return result

        env.step = observed_step
        try:
            solve(env, info["arm"])
        except (Unplanned, EpisodeOver):
            pass
        if frames[-1][0] != n:
            capture()
        indices = sorted(set(round(i * (len(frames) - 1) / 3) for i in range(4)))
        outcome = "success" if ev.success else ev.failure or "goal not reached"
        return f"{stage} | seed {seed} | {ev.label} | {outcome}", [
            frames[i] for i in indices
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    trials = [("extract", 521000), ("place", 521000), ("place", 521001)]
    sheet = Image.new("RGB", (800, len(trials) * 345), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (stage, seed) in enumerate(trials):
        title, frames = record(stage, seed)
        top = 345 * row
        draw.text((4, top + 2), title, fill="black")
        for col, (step, imgs) in enumerate(frames):
            left = col * 200
            draw.text(
                (left + 4, top + 19), f"action {step}: wide / wrist", fill="black"
            )
            for i, im in enumerate(imgs):
                sheet.paste(im, (left, top + 39 + 150 * i))
    sheet.save(args.out, quality=85)

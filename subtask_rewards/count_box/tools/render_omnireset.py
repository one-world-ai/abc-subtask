"""Render low, level and high seed-generated carries with a scripted joint controller."""

import argparse
import json
from pathlib import Path

import abc_sim
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from subtask_rewards.count_box.tools.omnireset_coverage import geometry
from subtask_rewards.seeded_transfer.rollouts import Unplanned, solve

W, H = 576, 336


def letter(size):
    """Use a readable caption size on macOS and Linux."""
    for name in ("/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def project(renderer, pos, fovy):
    """Project a MuJoCo point onto the actual rendered free-camera frame."""
    camera = mujoco.mjv_averageCamera(renderer.scene.camera[0], renderer.scene.camera[1])
    rel = pos - camera.pos
    scale = .5 * H / np.tan(np.deg2rad(fovy)/2) / (rel @ camera.forward)
    return (W/2 + scale * (rel @ np.cross(camera.forward, camera.up)),
            H/2 - scale * (rel @ camera.up))


def captures(env, renderer, title):
    """Render orthogonal views and annotate only the object centre and local rim-height reference."""
    ev, d = env.subtask, env.data
    obj = d.subtree_com[ev.scene.bodies[ev.target]]
    goal = ev.destination(d)
    rim = [obj[0], obj[1], goal[2]]
    image = Image.new("RGB", (2*W, H+66), "#142535")
    draw = ImageDraw.Draw(image)
    for n,(az,el) in enumerate(((88.,-12.),(20.,-38.))):
        camera=mujoco.MjvCamera()
        camera.lookat[:]=[.54, 0., .94]
        camera.azimuth, camera.elevation, camera.distance=az,el,1.40
        # The front wall occludes the side view. Hide only the three enclosure
        # visuals for this diagnostic render and immediately restore their groups.
        wall_ids = [env.model.geom(w).id for w in ("left_wall","right_wall","back_wall")]
        groups = env.model.geom_group[wall_ids].copy()
        options = mujoco.MjvOption()
        try:
            if n == 0:
                env.model.geom_group[wall_ids] = 5
                options.geomgroup[5] = 0
            renderer.update_scene(d,camera=camera,scene_option=options)
            view=Image.fromarray(renderer.render())
        finally:
            env.model.geom_group[wall_ids] = groups
        vd=ImageDraw.Draw(view)
        ox,oy=project(renderer,obj,env.model.vis.global_.fovy)
        if n==0:
            rx,ry=project(renderer,np.array(rim),env.model.vis.global_.fovy)
            vd.line((rx-34,ry,rx+34,ry),fill="#54dfed",width=2)
            vd.line((ox,oy,rx,ry),fill="#54dfed",width=1)
        vd.ellipse((ox-10,oy-10,ox+10,oy+10),outline="#ffbd4a",width=3)
        image.paste(view,(n*W,53))
    draw.text((12,4),title,fill="white",font=letter(18))
    draw.text((12,28),f"Object centre vs box rim: {(obj[2]-goal[2])*100:+.1f} cm   |   Orange: target   Cyan: rim height at target XY",fill="#dbeaf0",font=letter(15))
    return image


def record(env, output, level, seed):
    """Save the actual scripted rollout and its first frame, with the original seed in the filename."""
    _,info=env.reset(seed=seed)
    ev = env.subtask
    measurements=geometry(env)
    renderer=mujoco.Renderer(env.model,height=H,width=W)
    writer=imageio.get_writer(output/f"carry-{level}-{seed}.mp4",fps=15,codec="libx264",quality=7,macro_block_size=1,ffmpeg_log_level="error")
    caption=f"Count box | {level} start | seed {seed} | scripted MuJoCo rollout"
    original=env.step
    n=0
    try:
        initial=captures(env,renderer,caption)
        initial.save(output/f"carry-{level}-{seed}.png")
        for _ in range(9):
            writer.append_data(np.asarray(initial))
        def frame_step(*args,**kwargs):
            nonlocal n
            result=original(*args,**kwargs)
            n+=1
            if n%2==0:
                writer.append_data(np.asarray(captures(env,renderer,caption)))
            return result
        env.step=frame_step
        reason=""
        try:
            solve(env,info["arm"])
        except Unplanned as exc:
            reason=str(exc)
        verdict="SUCCESS" if ev.success else ev.failure or reason or "unfinished"
        last=captures(env,renderer,caption+" | "+verdict)
        for _ in range(12):
            writer.append_data(np.asarray(last))
        return initial,dict(level=level,seed=seed,action_steps=n,success=ev.success,verdict=verdict,**measurements)
    finally:
        env.step=original
        writer.close()
        renderer.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seeds",type=int,nargs=3,default=[312950,312925,312921])
    args=parser.parse_args()
    env=abc_sim.make_env(task="count_into_opaque_box__carry",render_cameras=False)
    initial_frames=[]
    results=[]
    try:
        for level,seed in zip(("low","level","high"),args.seeds):
            frame,row=record(env,args.output,level,seed)
            initial_frames.append(frame)
            results.append(row)
    finally:
        env.close()
    sheet=Image.new("RGB",(2*W,(H+66)*3))
    for i,frame in enumerate(initial_frames):sheet.paste(frame,(0,i*(H+66)))
    sheet.save(args.output/"carry-heights.png")
    (args.output/"carry-media.json").write_text(json.dumps(results,indent=2)+"\n")

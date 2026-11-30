"""Invalid starts never reach the trainer: ``env.reset(seed=s)`` of the suite's RL envs skips them.

The RL envs of the suite (ABC pick ``<task>__pick``, Real2Gym class / object envs ``r2g_<task>__pick_*`` /
``__obj_*``, single-stage envs ``<task>__stage_<stage>``) reset through ``reset_valid`` (make_env turns it on for them:
``env.skip_invalid_starts``). A start is invalid when

  spec       the evaluator's episode spec is not valid (ABC pick / Real2Gym: spec ``valid`` false, e.g. the target spawned
             inside the table or buried under a look-alike; Real2Gym: no accepted target; stage: no true instruction),
  unsettled  the robot is held still (arm joints commanded to where they are; grippers open, or for a stage start the
             saved gripper command) on a copy of the start. Watched: every free object in the workspace (x -0.3..1.5,
             |y| <= 1.0, z 0.5..2.0 m) that has collision geometry and that the robot does not touch at the start.
             First a settle-in of SETTLE_IN_S (0.5 s; ABC's randomizers deal objects a few mm - cm above their support
             and do not settle them), during which no watched object may fall > FALL_M (10 cm: off the table, through
             a support) and the objects the instruction names (the spec's target / accepted objects) may not roll or
             topple (some point of them moves > TARGET_SETTLE_M = 5 cm horizontally, a position word's margin, or they
             turn > TARGET_TURN_DEG = 45 deg: the instruction was rendered for the pose they were dealt in). Then
             CHECK_S (1.0 s) in which no
             watched object may move > MOVE_M (1 cm: the farthest corner of any of its collision geoms' boxes) or turn
             > TILT_DEG (5 deg) from where it landed. A turn is the largest change of direction of the object's
             principal axes that its shape makes visible (axes whose principal moments differ from both others by
             > 15 %): a sphere has none, a bottle lying on its side only its long axis (rolling in place is not a
             turn), a plate only its normal. The sim guard reporting a contact blow-up there is unsettled too,
  trivial    the env's own check reports success (or a latched failure) within those 1.5 s of doing nothing
             (success needs the goal held 0.5 s, so this is "success already true at reset"),
  sampling   the randomizer could not place the layout (RandomizationSamplingError).

The check runs on a copy of the MjData and a deep copy of the evaluator: the env itself is left exactly as the plain
reset left it, so a valid start is byte-identical to the start the env gave before this module existed (every
recorded eval episode still replays). If the start of ``s`` is invalid, the derived seeds ``s + k * STRIDE``
(k = 1 .. MAX_SKIPS, STRIDE = 1_000_003) are tried in order and the first valid one is used. If none is valid the
start of ``s`` itself is used and flagged (``start_valid`` false). ``reset(seed=None)`` draws a seed (fresh entropy) such
that neither it nor any of its derived seeds is an eval world seed (EVAL_SEEDS: 20260511 - 20260550).

Recorded: reset ``info`` gets ``seed_requested``, ``seed_used``, ``start_skipped`` (seeds rejected before the used
one), ``start_valid`` and ``start_check`` (the rejected seeds with reasons, whether the seed was drawn, check time);
``env.start_info`` keeps the same, and ``env.evaluate_task()`` adds ``seed_requested`` / ``seed_used`` /
``start_skipped`` / ``start_valid`` to the evaluator info. ``options={"skip_invalid": False}`` (or a stage env's forced
``options={"row": k}``) resets to exactly the asked start, still checked and flagged. Env var
``ABC_SKIP_INVALID_STARTS=0`` turns skipping off for every env built afterwards.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import mujoco
import numpy as np

STRIDE = 1_000_003
MAX_SKIPS = 20
EVAL_SEEDS = (20260511, 20260550)  # the eval world seeds (run_seed 20260511 + world 0 .. 39), inclusive
SEED_HI = 2**31 - 1 - (MAX_SKIPS + 1) * STRIDE  # drawn seeds and their derived seeds stay below 2**31
SETTLE_IN_S = 0.5  # held still first: objects dealt above their support land (ABC's randomizers do not settle)
CHECK_S = 1.0     # then held still this long: nothing may move > MOVE_M or turn > TILT_DEG
MOVE_M = 0.01
TILT_DEG = 5.0
FALL_M = 0.10     # nor fall this far over both (off the table, through a support)
# the named objects may not roll farther than a position word's margin (abc_pick MARGIN) nor topple in the settle-in
TARGET_SETTLE_M, TARGET_TURN_DEG = 0.05, 45.0
DEGENERATE = 0.15  # principal moments this close (relative) make their axes invisible (round about that axis)
WORKSPACE = ((-0.3, 1.5), (-1.0, 1.0), (0.5, 2.0))  # watched objects start inside this box (parked ones do not)
OPEN_GRIP = 0.0475  # gripper ctrl of an open gripper (the randomizers' settle and the idle check hold it there)


def family(env) -> str | None:
    """'stage' | 'abc_pick' | 'real2gym' (class / object envs) for the suite's RL envs, else None."""
    ev = getattr(env, "_task_evaluator", None)
    if ev is None:
        return None
    if getattr(ev, "stage_env", False):
        return "stage"
    name = getattr(getattr(env, "_task_spec", None), "evaluator_name", None)
    if name == "abc_pick":
        return "abc_pick"
    if name == "real2gym" and getattr(ev, "variant", None) in getattr(ev, "SUBTASKS", ("pick", "obj")):
        return "real2gym"
    return None


def derived_seed(seed: int, k: int) -> int:
    return int(seed) + int(k) * STRIDE


def is_eval_seed(seed: int) -> bool:
    return EVAL_SEEDS[0] <= int(seed) <= EVAL_SEEDS[1]


def draw_seed(rng: np.random.Generator) -> int:
    """A training seed: neither it nor any of its derived seeds is an eval world seed."""
    while True:
        s = int(rng.integers(0, SEED_HI))
        if not any(is_eval_seed(derived_seed(s, k)) for k in range(MAX_SKIPS + 1)):
            return s


# ---------------------------------------------------------------------------------------------------- the check
def spec_status(env, fam: str | None) -> tuple[bool, str]:
    ev = env._task_evaluator
    if fam == "stage":
        sp = getattr(ev, "episode_spec", None) or {}
        ok = sp.get("prompt_ok") is not False and bool(sp.get("instruction"))
        return ok, "" if ok else f"stage spec: {sp.get('prompt_why') or 'no instruction'}"
    if fam in ("abc_pick", "real2gym"):
        sp = ev.debug_spec() if hasattr(ev, "debug_spec") else None
        sp = sp or {}
        ok = bool(sp.get("valid"))
        if fam == "real2gym":
            ok = ok and bool(sp.get("targets"))
        if ok:
            return True, ""
        why = sp.get("reason") or "; ".join(str(n) for n in (sp.get("notes") or [])[-2:]) or "spec not valid"
        return False, f"spec: {why}"
    return True, ""


def _free_objects(m: mujoco.MjModel) -> list[tuple[str, int, list[int]]]:
    """(name, body, collision geoms of its subtree) of every free-joint body that is not part of the robot."""
    name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"
    root = np.asarray(m.body_rootid)
    out = []
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        b = int(m.jnt_bodyid[j])
        if name(b).startswith(("left_", "right_")):
            continue
        geoms = [g for g in range(m.ngeom) if int(root[m.geom_bodyid[g]]) == b]
        out.append((name(b), b, [g for g in geoms if m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0]))
    return out


def _corners(m: mujoco.MjModel, geoms: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(geom index per corner, corner in the geom's frame): the 8 corners of each geom's bounding box."""
    sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    gi, loc = [], []
    for k, g in enumerate(geoms):
        c, h = np.asarray(m.geom_aabb[g][:3], float), np.asarray(m.geom_aabb[g][3:], float)
        gi.append(np.full(8, k))
        loc.append(c + sg * h)
    return np.concatenate(gi), np.concatenate(loc)


def _points(d: mujoco.MjData, geoms: list[int], gi: np.ndarray, loc: np.ndarray) -> np.ndarray:
    xp = d.geom_xpos[geoms][gi]
    xm = d.geom_xmat[geoms].reshape(-1, 3, 3)[gi]
    return xp + np.einsum("nij,nj->ni", xm, loc)


def _visible_axes(m: mujoco.MjModel, b: int) -> np.ndarray:
    """Indices of the principal axes of body b that its shape makes visible (moment unlike both others)."""
    inert = np.asarray(m.body_inertia[b], float)
    out = []
    for i in range(3):
        others = [inert[j] for j in range(3) if j != i]
        if all(abs(inert[i] - o) > DEGENERATE * max(inert[i], o, 1e-12) for o in others):
            out.append(i)
    return np.asarray(out, int)


def _turn_deg(R0: np.ndarray, R: np.ndarray, axes: np.ndarray) -> float:
    if not len(axes):
        return 0.0
    c = np.abs(np.sum(R0[:, axes] * R[:, axes], axis=0))
    return float(np.degrees(np.arccos(np.clip(c.min(), -1.0, 1.0))))


def named_objects(env, fam: str | None) -> set[str]:
    """Body names of the objects the episode's instruction names (target and accepted look-alikes)."""
    ev = env._task_evaluator
    if fam == "stage":
        sp = getattr(ev, "episode_spec", None) or {}
        return {sp["target"]} if sp.get("target") else set()
    sp = (ev.debug_spec() if hasattr(ev, "debug_spec") else None) or {}
    names = set(sp.get("accepted") or []) | set(sp.get("targets") or [])
    if sp.get("target"):
        names.add(sp["target"])
    return {n for n in names if isinstance(n, str)}


def _robot_touched(m: mujoco.MjModel, d: mujoco.MjData, objs) -> set[int]:
    root = np.asarray(m.body_rootid)
    robot = np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(r)) or "").startswith(("left_", "right_"))
                      for r in range(m.nbody)])
    groot = root[np.asarray(m.geom_bodyid)]
    free = {b for _, b, _ in objs}
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        r1, r2 = int(groot[c.geom1]), int(groot[c.geom2])
        if robot[r1] and r2 in free:
            out.add(r2)
        elif robot[r2] and r1 in free:
            out.add(r1)
    return out


def _evaluator_copy(env):
    """A deep copy of the env's evaluator that shares the model (and every env-level object) with the env."""
    memo: dict[int, Any] = {}
    for obj in (env, env.model, env.data, getattr(env, "_task_randomizer", None), getattr(env, "_task_runtime", None),
                getattr(env, "_sim_guard", None), getattr(env, "renderer", None), getattr(env, "_camera_provider", None)):
        if obj is not None:
            memo[id(obj)] = obj
    return copy.deepcopy(env._task_evaluator, memo)


def _evaluate(ev, m, d):
    fn = getattr(ev, "evaluate_model_data", None)
    if fn is not None:
        return fn(m, d)
    return ev.evaluate_qpos_batch(np.asarray(d.qpos, dtype=np.float32)[None, :])


def settle_check(env, fam: str | None, *, settle_in_s: float = SETTLE_IN_S, check_s: float = CHECK_S,
                 move_m: float = MOVE_M, tilt_deg: float = TILT_DEG, fall_m: float = FALL_M,
                 trace: bool = False) -> dict[str, Any]:
    """Hold the robot still on a copy of the env's state: ``settle_in_s`` for what was dealt onto its support to land,
    then ``check_s`` in which no watched object may move > ``move_m`` or tilt > ``tilt_deg`` from where it is at the
    end of the settle-in; over both, none may fall > ``fall_m`` (off the table / through a support). Reports that and
    what the env's own check said. The env (data, evaluator, guard) is not touched."""
    tt = {"copy": 0.0, "physics": 0.0, "evaluate": 0.0}
    t0 = time.perf_counter()
    m = env.model
    d = mujoco.MjData(m)
    mujoco.mj_copyData(d, m, env.data)
    mujoco.mj_forward(m, d)
    qpos = np.asarray(d.qpos)
    for i, ci in enumerate(env._ctrl_indices):
        if i in env._gripper_set:
            if fam != "stage":  # a stage start keeps its saved gripper command (a held object stays held)
                d.ctrl[ci] = OPEN_GRIP
        else:
            d.ctrl[ci] = qpos[env._qpos_indices[i]]
    objs = _free_objects(m)
    touched = _robot_touched(m, d, objs)
    named = named_objects(env, fam)
    (x0, x1), (y0, y1), (zl, zh) = WORKSPACE
    watch = []
    for n, b, geoms in objs:
        if b in touched or not geoms:  # held by the robot, or nothing that collides
            continue
        c = d.xpos[b]
        if not (x0 <= c[0] <= x1 and y0 <= c[1] <= y1 and zl <= float(np.min(d.geom_xpos[geoms, 2])) <= zh):
            continue
        gi, loc = _corners(m, geoms)
        watch.append((n, b, geoms, gi, loc, _visible_axes(m, b)))
    P0 = {w[0]: _points(d, w[2], w[3], w[4]) for w in watch}
    R0 = {w[0]: d.ximat[w[1]].reshape(3, 3).copy() for w in watch}
    z0 = {n: float(P0[n][:, 2].min()) for n in P0}
    guard = None
    g0 = getattr(env, "_sim_guard", None)
    if g0 is not None:
        from abc_sim.sim_guard import SimGuard

        kw = {k: getattr(g0, k) for k in ("depth", "jump", "track", "nudge", "retries", "launch_dv", "max_lin",
                                           "max_force", "wedge_dv", "wedge_dw", "fix")}
        guard = SimGuard(m, d, **kw)
    ev = _evaluator_copy(env) if env._task_evaluator is not None else None
    tt["copy"] = time.perf_counter() - t0
    dec = max(1, int(getattr(env, "_control_decimation", 17)))
    ctrl_dt = dec * float(m.opt.timestep)
    n_in = int(np.ceil(settle_in_s / ctrl_dt - 1e-9))
    n_all = n_in + int(np.ceil(check_s / ctrl_dt - 1e-9))
    move_in = {n: 0.0 for n, *_ in watch}  # settle-in: horizontal motion of the farthest point / turn
    turn_in = {n: 0.0 for n, *_ in watch}
    move = {n: 0.0 for n, *_ in watch}
    tilt = {n: 0.0 for n, *_ in watch}
    fall = {n: 0.0 for n, *_ in watch}
    P1 = R1 = None
    success_at = failed_at = fault = None
    failed_why = ""
    rows = []
    for k in range(n_all + 1):
        if k:
            ts = time.perf_counter()
            for _ in range(dec):
                if guard is not None:
                    guard.step(m, d)
                else:
                    mujoco.mj_step(m, d)
            tt["physics"] += time.perf_counter() - ts
        if ev is not None:
            ts = time.perf_counter()
            r = _evaluate(ev, m, d)
            if r is not None:
                info = r.to_info(squeeze=True)
                if success_at is None and bool(r.success[0]):
                    success_at = k
                f = info.get("failed")
                if failed_at is None and f and not info.get("sim_fault"):
                    failed_at, failed_why = k, (f if isinstance(f, str) else "failed")
            tt["evaluate"] += time.perf_counter() - ts
        if guard is not None and fault is None:
            fault = guard.poll().get("fault")
        for n, b, geoms, gi, loc, axes in watch:
            P = _points(d, geoms, gi, loc)
            R = d.ximat[b].reshape(3, 3)
            fall[n] = max(fall[n], z0[n] - float(P[:, 2].min()))
            if k <= n_in:
                move_in[n] = max(move_in[n], float(np.max(np.linalg.norm((P - P0[n])[:, :2], axis=1))))
                turn_in[n] = max(turn_in[n], _turn_deg(R0[n], R, axes))
            else:
                move[n] = max(move[n], float(np.max(np.linalg.norm(P - P1[n], axis=1))))
                tilt[n] = max(tilt[n], _turn_deg(R1[n], R, axes))
        if k == n_in:  # the reference pose: where the dealt objects landed
            P1 = {w[0]: _points(d, w[2], w[3], w[4]) for w in watch}
            R1 = {w[0]: d.ximat[w[1]].reshape(3, 3).copy() for w in watch}
        if trace:
            rows.append({"t": round(float(d.time), 4), "move_in": round(max(move_in.values(), default=0.0), 5),
                         "move": round(max(move.values(), default=0.0), 5)})
    toppled = sorted((n for n in move_in if n in named and (move_in[n] > TARGET_SETTLE_M or turn_in[n] > TARGET_TURN_DEG)),
                     key=lambda n: -move_in[n])
    moved = sorted((n for n in move if move[n] > move_m or tilt[n] > tilt_deg), key=lambda n: -move[n])
    fell = sorted((n for n in fall if fall[n] > fall_m), key=lambda n: -fall[n])
    worst = max(move, key=move.get) if move else None
    out = {"watched": len(watch), "robot_touched": len(touched), "moved": moved, "fell": fell, "toppled": toppled,
           "named": sorted(named), "named_watched": sorted(n for n in named if n in move_in),
           "max_move_m": round(move[worst], 5) if worst else 0.0, "max_move_obj": worst or "",
           "max_tilt_deg": round(max(tilt.values()), 3) if tilt else 0.0,
           "max_settle_in_m": round(max(move_in.values()), 5) if move_in else 0.0,
           "max_settle_in_turn_deg": round(max(turn_in.values()), 2) if turn_in else 0.0,
           "max_fall_m": round(max(fall.values()), 4) if fall else 0.0,
           "success_at": success_at, "failed_at": failed_at, "failed_why": failed_why, "fault": fault,
           "seconds": round(n_all * ctrl_dt, 4), "time_s": {k: round(v, 4) for k, v in tt.items()}}
    if moved:
        out["moved_detail"] = {n: [round(move[n], 4), round(tilt[n], 2)] for n in moved[:6]}
    if toppled:
        out["toppled_detail"] = {n: [round(move_in[n], 4), round(turn_in[n], 2)] for n in toppled[:6]}
    if fell:
        out["fell_detail"] = {n: [round(fall[n], 3), round(z0[n], 3)] for n in fell[:6]}
    if trace:
        out["trace"] = rows
    return out


def check_start(env, fam: str | None = None) -> dict[str, Any]:
    """Is the start the env was just reset to valid? -> {"ok", "why", "spec_ok", "settle": {...}}."""
    fam = family(env) if fam is None else fam
    spec_ok, why = spec_status(env, fam)
    st = settle_check(env, fam)
    reasons = [why] if not spec_ok else []
    if st["moved"]:
        d = st.get("moved_detail", {})
        n0 = st["moved"][0]
        reasons.append(f"unsettled: {len(st['moved'])} object(s) still moving after the settle-in, e.g. {n0} "
                       f"{d.get(n0, ['?', '?'])[0]} m, {d.get(n0, ['?', '?'])[1]} deg")
    if st["toppled"]:
        d = st.get("toppled_detail", {})
        n0 = st["toppled"][0]
        reasons.append(f"unsettled: the named {n0} rolled / toppled in the settle-in ({d.get(n0, ['?', '?'])[0]} m, "
                       f"{d.get(n0, ['?', '?'])[1]} deg)")
    if st["fell"]:
        d = st.get("fell_detail", {})
        n0 = st["fell"][0]
        reasons.append(f"unsettled: {len(st['fell'])} object(s) fell with no action, e.g. {n0} {d.get(n0, ['?'])[0]} m")
    if st["fault"]:
        reasons.append(f"unsettled: sim fault with no action ({st['fault']})")
    if st["success_at"] is not None:
        reasons.append(f"trivial: success with no action (control step {st['success_at']})")
    if st["failed_at"] is not None:
        reasons.append(f"trivial: failed with no action (control step {st['failed_at']}: {st['failed_why']})")
    return {"ok": not reasons, "why": "; ".join(reasons), "spec_ok": spec_ok, "settle": st}


# ---------------------------------------------------------------------------------------------------- the reset
def reset_valid(env, seed: int | None = None, options: dict | None = None):
    """``env.reset(seed=..., options=...)`` with invalid starts skipped (see the module doc). Returns ``(obs, info)``."""
    t0 = time.perf_counter()
    fam = family(env)
    drawn = seed is None
    if drawn:
        rng = getattr(env, "_start_seed_rng", None)
        if rng is None:
            rng = env._start_seed_rng = np.random.default_rng()
        seed = draw_seed(rng)
    seed = int(seed)
    opts = dict(options) if options else None
    forced = bool(opts) and (opts.pop("skip_invalid", True) is False or opts.get("row") is not None)
    opts = opts or None
    tries = 0 if forced else MAX_SKIPS
    rejected: list[dict[str, Any]] = []
    obs = info = check = None
    used = None
    for k in range(tries + 1):
        s = derived_seed(seed, k)
        try:
            obs, info = env.reset_base(seed=s, options=opts, randomize=True)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ != "RandomizationSamplingError" or forced:
                raise
            rejected.append({"seed": s, "why": f"sampling: {e}"[:300]})
            continue
        check = check_start(env, fam)
        if check["ok"] or forced:
            used = s
            break
        rejected.append({"seed": s, "why": check["why"][:300]})
    valid = bool(check and check["ok"] and used is not None)
    if used is None:  # no valid start among the derived seeds: the requested seed's own start, flagged
        used = seed
        obs, info = env.reset_base(seed=seed, options=opts, randomize=True)
        check = check_start(env, fam)
        valid = False
    skipped = len(rejected)
    meta = {"seed_requested": seed, "seed_used": int(used), "start_skipped": int(skipped), "start_valid": valid,
            "start_check": {"seed_drawn": drawn, "rejected": rejected, "family": fam or "",
                            "why": "" if valid else check["why"], "settle": {k: v for k, v in check["settle"].items()
                                                                             if k != "trace"},
                            "reset_s": round(time.perf_counter() - t0, 3)}}
    env.start_info = meta
    info = dict(info or {})
    info.update(meta)
    return obs, info


def start_metrics(env) -> dict[str, Any]:
    """The start's seed bookkeeping as flat evaluator metrics (empty before the first checked reset)."""
    si = getattr(env, "start_info", None)
    if not si:
        return {}
    return {"seed_requested": si["seed_requested"], "seed_used": si["seed_used"],
            "start_skipped": si["start_skipped"], "start_valid": si["start_valid"]}


__all__ = ["STRIDE", "MAX_SKIPS", "EVAL_SEEDS", "SETTLE_IN_S", "CHECK_S", "FALL_M", "named_objects", "MOVE_M", "TILT_DEG", "family", "derived_seed",
           "is_eval_seed", "draw_seed", "spec_status", "settle_check", "check_start", "reset_valid", "start_metrics"]

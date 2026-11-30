"""Pick subtask for ABC sim tasks (sim task ``<task>__pick``: the task's own scene and randomizer, this check instead of
the task's).

An env is (start state, instruction, check), and the check passes if and only if the instruction was carried out. At
reset the evaluator resolves a spec from the layout (``resolve_at_reset``; the env's live prompt becomes the rendered
instruction, the spec is in every evaluation's metrics and in ``debug_spec()``):

  target       one object. Tasks whose directive names an object (fruit on plate, clutter, put_relative, eraser, brush,
               headphones, the hand-over item, the cup holding the beads, the top plate of a stack) use that object;
               tasks with interchangeable objects (bottles, mugs, plates, lego, nuts / bolts, chess pieces to set up,
               counting objects, conveyor objects) choose one instance from the reset seed among the instances that an
               instruction can single out. When none can be singled out the instruction carries no position word and
               every object its description fits is accepted (spec ``accepted``, ``unambiguous`` false).
  description  <position word> <features> <identity> <where it starts>. Identity and features come from the task's
               randomization metadata (category labels, counting-object attributes) or are fixed by the task (lego
               colour, chess colour and piece, nut / bolt, plastic bottle, mug, plate), plus a colour word measured from
               the object's own materials and textures when one colour clearly dominates, over its whole surface
               and over the faces turned up or down in the reset pose (``_Albedo``; else no colour word). Where it
               starts: the table side (y >= +0.08 left, <= -0.08 right, else middle) or the fixture it starts on / in
               (tray, storage tin, chessboard, conveyor belt, the stack). A position word (front / rear / left / right;
               smaller x is front = nearer the robot, larger y is left) is added when another object of the same
               identity and state starts in the same place (or within 4 cm of that table side), and only when the
               target is the extreme one: centres >= 0.05 m apart and the whole extents separated along that axis.
               No internal body names.
  arm          the arm on the target's side of the table's centre line (y >= 0: the left arm, base at y = +0.31; else
               the right arm, base at y = -0.31). On the moving conveyor belt: the arm the belt carries the target to.
  instruction  "Move the <arm> arm to the <description> and grasp it, then lift it off the table." (the training
               labels' style; "off the tray / stack / conveyor belt / chessboard", "up" for the storage tin).
  check        for >= hold_s (0.5 s) of sim time without a break: both fingers of the designated arm touch the target
               (an accepted object); its lowest point is >= lift_m (3 cm) above its rest height and above the table
               top; and it is off its support: it touches nothing but the designated arm, what it carries (the objects
               inside it at reset: the beads in the cup) and objects the same gripper pinches. So a plate tilted up by
               one edge, a mug dragged on its tray, an object held against the table, a fixture, the other arm or the
               object under it do not pass. Rest height: its lowest point at reset, lowered whenever it sits lower
               with no finger on it (objects are dealt a few mm above their support and settle; a target pushed off
               its tray / stack / belt has to be lifted from where it then lies). The lowest point is computed from
               the collision geometry (mesh vertices, primitive supports), not from the body's inertial frame: several
               ABC object bodies carry an inertial frame about 1 m from the object, so its height changes with any
               small rotation.

Reward: 1 on success, else progress = 0.3 while the designated arm pinches the target + 0.4 x lift fraction + 0.29 x
hold fraction (0 with nothing pinched). Metrics that do not gate: ``wrong_arm`` (the other arm pinched and lifted the
target), ``wrong_object`` (some arm pinched and lifted another object), ``disturbed`` (objects other than the target
and what it carries displaced > 5 cm), ``target_off_table``; each also latched as ``*_ever`` / ``disturbed_max``.
``clear`` / ``touching`` say what, if anything, the target still rests against.

The hold is timed on ``data.time``. An evaluation of the same state at the same time (the env evaluates inside
``step`` and the eval client evaluates again) adds no time; a new state at an unchanged time (state replay,
``evaluate_qpos_batch`` over a trajectory) counts as one control step (0.034 s). One world per evaluator.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

import mujoco
import numpy as np

from abc_sim.task_eval.openwam_tasks import _Base, _finger_geoms
from abc_sim.task_specs import ABC_PICK_TITLES as TITLES

SIDE_Y = 0.08     # table-side clause boundary
SIDE_TOL = 0.04   # look-alikes this close to a side boundary count on both sides
MARGIN = 0.05     # a position word needs the centres this far apart from every look-alike ...
GAP = 0.0         # ... and the whole extents separated by at least this much along that axis
DISTURB_M = 0.05
TABLE_Z = 0.70    # below this an object is off the table (or parked)
CONTROL_DT = 0.034  # one control step of every ABC task (physics_dt x control_decimation)
SIDES = ("left", "middle", "right")
SCENE, LEFT_ARM, RIGHT_ARM = -1, -2, -3   # what touches an object, besides other free objects (their body ids)

# fixtures an object can start on / in: body, clause, how the lift is worded, does the fixture move its load
FIXTURES = {
    "turn_mug_right_side_up": (("tray", "on the {color}tray", "off the tray", False),),
    "set_up_chess_pieces_on_board": (("tin_box", "in the storage tin", "up", False),
                                     ("chessboard", "on the chessboard", "off the chessboard", False)),
    "conveyor_pick": (("conveyor_belt", "on the conveyor belt", "off the conveyor belt", True),),
}

_COLORS = ("red", "orange", "brown", "yellow", "green", "blue", "purple", "pink", "black", "white", "grey")


def _words(text: str) -> str:
    """snake / camel case label -> plain words without digits."""
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(text)).replace("_", " ").lower()
    return " ".join(w for w in text.split() if not any(c.isdigit() for c in w))


def color_codes(rgb: np.ndarray) -> np.ndarray:
    """Colour name index into _COLORS per RGB row (values 0..1); -1 where no name is safe."""
    rgb = np.atleast_2d(np.asarray(rgb, dtype=np.float64))[:, :3]
    mx, mn = rgb.max(axis=1), rgb.min(axis=1)
    v = mx
    d = mx - mn
    s = np.where(mx > 1e-9, d / np.maximum(mx, 1e-9), 0.0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    dd = np.maximum(d, 1e-9)
    h = np.where(mx == r, ((g - b) / dd) % 6.0, np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)) * 60.0
    out = np.full(len(rgb), -1, dtype=np.int64)
    idx = {c: i for i, c in enumerate(_COLORS)}
    chroma = (s >= 0.35) & (v >= 0.25)
    out[chroma & ((h < 12) | (h >= 345))] = idx["red"]
    out[(s >= 0.65) & (h >= 20) & (h < 40) & (v >= 0.7)] = idx["orange"]   # tan / wood tones in between get no name
    out[chroma & (h >= 15) & (h < 42) & (v < 0.6)] = idx["brown"]
    out[chroma & (h >= 48) & (h < 68) & (v >= 0.6)] = idx["yellow"]
    out[chroma & (h >= 80) & (h < 160)] = idx["green"]
    out[chroma & (h >= 190) & (h < 255)] = idx["blue"]
    out[chroma & (h >= 270) & (h < 310)] = idx["purple"]
    out[chroma & (h >= 315) & (h < 345) & (v >= 0.6)] = idx["pink"]
    out[(s < 0.12) & (v >= 0.85)] = idx["white"]
    out[(s < 0.12) & (v >= 0.3) & (v <= 0.65)] = idx["grey"]
    out[v < 0.15] = idx["black"]
    return out


def color_name(rgb) -> str | None:
    c = int(color_codes(np.asarray(rgb, dtype=np.float64)[:3])[0])
    return _COLORS[c] if c >= 0 else None


class _Albedo:
    """Dominant surface colour of a body from its visible geoms: material / geom rgba times the texture sampled at
    each mesh face. A name is returned only when one colour covers >= ``share`` of the surface area and >= ``up_share``
    of the area weighted by how much each face is turned up or down in the reset pose (what a camera above the table
    sees of an object: an upside-down mug shows its base), under both texture row conventions."""

    def __init__(self, model: mujoco.MjModel, share: float = 0.7, up_share: float = 0.6) -> None:
        self.m, self.share, self.up_share = model, float(share), float(up_share)
        try:
            self._role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        except Exception:  # noqa: BLE001
            self._role = 1

    def _texture(self, matid: int):
        m = self.m
        if matid < 0:
            return None
        texid = m.mat_texid[matid]
        texid = int(np.ravel(texid)[self._role]) if np.ndim(texid) else int(texid)
        if texid < 0 or int(m.tex_type[texid]) != int(mujoco.mjtTexture.mjTEXTURE_2D):
            return None
        h, w, n = int(m.tex_height[texid]), int(m.tex_width[texid]), int(m.tex_nchannel[texid])
        a = int(m.tex_adr[texid])
        return np.asarray(m.tex_data[a:a + h * w * n]).reshape(h, w, n)[:, :, :3]

    def _geom_samples(self, g: int, data=None):
        """-> (rgb rows under row convention A, under convention B, area weights, alpha, |world z of the face normal|)."""
        m = self.m
        matid = int(m.geom_matid[g])
        rgba = np.asarray(m.mat_rgba[matid] if matid >= 0 else m.geom_rgba[g], dtype=np.float64)
        base = rgba[:3]
        tex = self._texture(matid)
        if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(m.geom_dataid[g])
            fa, fn = int(m.mesh_faceadr[mesh]), int(m.mesh_facenum[mesh])
            va, vn = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
            if fn == 0:
                return None
            verts = np.asarray(m.mesh_vert[va:va + vn], dtype=np.float64)
            faces = np.asarray(m.mesh_face[fa:fa + fn], dtype=np.int64)
            tri = verts[faces]
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            norm = np.linalg.norm(cross, axis=1)
            area = 0.5 * norm
            up = np.ones(fn)
            if data is not None:
                up = np.abs((cross / np.maximum(norm, 1e-12)[:, None]) @ data.geom_xmat[g].reshape(3, 3)[2, :])
            ta = int(m.mesh_texcoordadr[mesh])
            if tex is not None and ta >= 0:
                tc = np.asarray(m.mesh_texcoord[ta:ta + int(m.mesh_texcoordnum[mesh])], dtype=np.float64)
                uv = tc[np.asarray(m.mesh_facetexcoord[fa:fa + fn], dtype=np.int64)].mean(axis=1)
                uv = (uv * np.asarray(m.mat_texrepeat[matid], dtype=np.float64)) % 1.0
                hgt, wid = tex.shape[:2]
                col = np.minimum((uv[:, 0] * wid).astype(np.int64), wid - 1)
                row_a = np.minimum((uv[:, 1] * hgt).astype(np.int64), hgt - 1)
                row_b = hgt - 1 - row_a
                return tex[row_a, col] / 255.0 * base, tex[row_b, col] / 255.0 * base, area, float(rgba[3]), up
            if tex is not None:
                mean = tex.reshape(-1, 3).mean(axis=0) / 255.0 * base
                return np.tile(mean, (fn, 1)), np.tile(mean, (fn, 1)), area, float(rgba[3]), up
            rows = np.tile(base, (fn, 1))
            return rows, rows, area, float(rgba[3]), up
        size = np.asarray(m.geom_size[g], dtype=np.float64)
        area = float(max(size[0] * size[1] + size[1] * size[2] + size[0] * size[2], size[0] ** 2, 1e-8))
        rows = (tex.reshape(-1, 3).mean(axis=0) / 255.0 * base)[None] if tex is not None else base[None]
        return rows, rows, np.array([area]), float(rgba[3]), np.ones(1)

    def shares(self, geoms: list[int], data=None, up: bool = False) -> np.ndarray:
        """(2, len(_COLORS) + 1) area share per colour name (last column: no safe name) for the two conventions;
        ``up``: faces weighted by how much they are turned up or down in the pose of ``data``."""
        hist = np.zeros((2, len(_COLORS) + 1))
        for g in geoms:
            s = self._geom_samples(int(g), data)
            if s is None:
                continue
            w = s[2] * s[4] if up else s[2]
            for k in (0, 1):
                codes = color_codes(s[k]) if s[3] >= 0.5 else np.full(len(s[2]), -1)
                np.add.at(hist[k], codes, w)  # code -1 lands in the last bin: no safe name
        tot = hist.sum(axis=1, keepdims=True)
        return hist / np.maximum(tot, 1e-12)

    def name(self, geoms: list[int], data=None) -> str | None:
        names = []
        for up, need in ((False, self.share), (True, self.up_share)):
            if up and data is None:
                continue
            sh = self.shares(geoms, data, up)
            for k in (0, 1):
                best = int(np.argmax(sh[k][:-1]))
                names.append(_COLORS[best] if sh[k][best] >= need else None)
        return names[0] if names and all(n == names[0] for n in names) else None


class _Hull:
    """World extent of a body's collision geometry at a state (exact for meshes: their vertices)."""

    def __init__(self, model: mujoco.MjModel, geoms: list[int]) -> None:
        self.m = model
        self.parts = []
        prim = (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID))
        for g in geoms:
            t = int(model.geom_type[g])
            if t == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh = int(model.geom_dataid[g])
                a, n = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                if n:
                    self.parts.append((int(g), t, np.asarray(model.mesh_vert[a:a + n], dtype=np.float64)))
            elif t in prim:
                self.parts.append((int(g), t, np.asarray(model.geom_size[g], dtype=np.float64)))

    @staticmethod
    def _support(t: int, shape: np.ndarray, d: np.ndarray) -> float:
        """Max of <p, d> over the geom in its own frame (d: a signed world axis in geom coordinates)."""
        if t == int(mujoco.mjtGeom.mjGEOM_MESH):
            return float((shape @ d).max())
        if t == int(mujoco.mjtGeom.mjGEOM_BOX):
            return float(np.abs(shape * d).sum())
        if t == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            return float(shape[0])
        if t == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            return float(shape[1] * abs(d[2]) + shape[0])
        if t == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            return float(shape[1] * abs(d[2]) + shape[0] * np.hypot(d[0], d[1]))
        return float(np.linalg.norm(shape * d))  # ellipsoid

    def extent(self, data: mujoco.MjData, axis: int, sign: float) -> float:
        """Largest (sign=+1) or smallest (sign=-1) world coordinate along ``axis``."""
        best = -np.inf
        for g, t, shape in self.parts:
            rot = data.geom_xmat[g].reshape(3, 3)
            best = max(best, sign * float(data.geom_xpos[g][axis]) + self._support(t, shape, sign * rot[axis, :]))
        return sign * best

    def bottom(self, data: mujoco.MjData) -> float:
        return self.extent(data, 2, -1.0)

    def aabb(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([self.extent(data, a, -1.0) for a in range(3)])
        hi = np.array([self.extent(data, a, 1.0) for a in range(3)])
        return lo, hi


class AbcPickEvaluator(_Base):
    def __init__(self, *, model: mujoco.MjModel, spec, lift_m: float = 0.03, hold_s: float = 0.5,
                 exclude: tuple[str, ...] = ()) -> None:
        self.lift_m, self.hold_s = float(lift_m), float(hold_s)
        self.exclude = tuple(exclude)
        self._seed: int | None = None
        self._override: dict[str, Any] = {}
        self._spec: dict[str, Any] | None = None
        self._target: int | None = None
        super().__init__(model=model, spec=spec)

    # ---- model bookkeeping -------------------------------------------------------------------------------------
    def _bind(self, model: mujoco.MjModel) -> None:
        super()._bind(model)
        m = model
        bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""
        self._bname = bname
        self._free: dict[str, int] = {}
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                b = int(m.jnt_bodyid[j])
                if not bname(b).startswith(("left_", "right_")):
                    self._free[bname(b)] = b
        free_ids = set(self._free.values())
        root = np.full(m.nbody, -1, dtype=np.int64)       # the free object a body belongs to
        for b in range(1, m.nbody):                       # bodies are ordered parent-first
            root[b] = b if b in free_ids else root[m.body_parentid[b]]
        self._geom_obj = root[np.asarray(m.geom_bodyid)]
        self._geom_code = np.zeros(m.ngeom, dtype=np.int64)  # 1 left lf, 2 left rf, 4 right lf, 8 right rf
        for g in _finger_geoms(m):
            n = bname(m.geom_bodyid[g])
            arm = 0 if n.startswith("left_") else 2
            fin = 0 if ("_lf_" in n or "left_finger" in n) else 1
            self._geom_code[g] = 1 << (arm + fin)
        top = np.arange(m.nbody)                           # the body's ancestor that hangs on the world
        for b in range(1, m.nbody):
            top[b] = b if m.body_parentid[b] == 0 else top[m.body_parentid[b]]
        side = np.array([1 if bname(t).startswith("left_") else 2 if bname(t).startswith("right_") else 0 for t in top])
        self._geom_arm = side[np.asarray(m.geom_bodyid)]     # 1: a geom of the left arm, 2: of the right arm
        self._geom_arm[self._geom_obj >= 0] = 0
        self._body_geoms: dict[int, list[int]] = {}
        for g in range(m.ngeom):
            self._body_geoms.setdefault(int(self._geom_obj[g]), []).append(g)
        self._hulls: dict[int, _Hull] = {}
        self._ctrl_dt = CONTROL_DT
        self._spec, self._target = None, None

    def _collision_geoms(self, geoms: list[int]) -> list[int]:
        m = self.model
        col = [g for g in geoms if m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0]
        return col or list(geoms)

    def _hull(self, body: int) -> _Hull:
        if body not in self._hulls:
            self._hulls[body] = _Hull(self.model, self._collision_geoms(self._body_geoms.get(body, [])))
        return self._hulls[body]

    def _subtree_geoms(self, body_name: str) -> list[int]:
        m = self.model
        rootb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if rootb < 0:
            return []
        bodies = {rootb}
        for b in range(m.nbody):
            if m.body_parentid[b] in bodies and b != 0:
                bodies.add(b)
        return [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies]

    # ---- episode state -----------------------------------------------------------------------------------------
    def reset(self, *, nworld: int = 1) -> None:
        super().reset(nworld=nworld)
        self._spec, self._target = None, None
        self._ok_since: float | None = None
        self._clock, self._last_time, self._last_key = 0.0, None, None
        self._zref: dict[int, float] = {}
        self._accepted: list[int] = []
        self._carried: set[int] = set()
        self._ok_body: int | None = None
        self._ever = {"wrong_arm": False, "wrong_object": False, "target_off_table": False}
        self._max_disturbed = 0

    def configure_from_randomization(self, model: mujoco.MjModel, randomization: object) -> None:
        seed = getattr(randomization, "seed", None)
        if seed is None and isinstance(randomization, Mapping):
            seed = randomization.get("seed")
        self._seed = None if seed is None else int(seed)
        super().configure_from_randomization(model, randomization)

    def _configure(self) -> None:
        self._spec, self._target = None, None

    def resolve_at_reset(self, model: mujoco.MjModel, data: mujoco.MjData, *, seed: int | None = None,
                         override: Mapping[str, Any] | None = None) -> str:
        """Resolve the episode's spec from the reset layout; returns the instruction (the env's live prompt).
        ``override`` (tests / probes): {"arm": "left" | "right", "target": body name}."""
        if model is not self.model:
            self._bind(model)
        if seed is not None:
            self._seed = int(seed)
        self._override = dict(override or {})
        mujoco.mj_kinematics(model, data)
        self._resolve(data)
        return self._spec["instruction"]

    @property
    def instruction(self) -> str | None:
        return self._spec["instruction"] if self._spec else None

    def debug_spec(self) -> dict[str, object] | None:
        return dict(self._spec) if self._spec else None

    # ---- the layout ----------------------------------------------------------------------------------------------
    def _present(self, data) -> dict[str, int]:
        out = {}
        for n, b in self._free.items():
            h = self._hull(b)
            if not h.parts:
                continue
            lo, hi = h.aabb(data)
            c = 0.5 * (lo + hi)
            if lo[2] >= TABLE_Z and 0.1 <= c[0] <= 1.1 and abs(c[1]) <= 0.8:
                out[n] = b
        return out

    def _catalog(self, env: str, data, present: dict[str, int]):
        """-> (objects [{body, name, key, ...}], candidate target names or None for every object, notes)."""
        meta, m = self._meta, self.model
        objs: list[dict[str, Any]] = []
        notes: list[str] = []

        def add(name, key, **kw):
            if name in present and key:
                objs.append(dict(body=present[name], name=name, key=key, **kw))

        def joint_bodies(joints):
            out = []
            for j in joints or []:
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, str(j))
                if jid >= 0:
                    out.append(self._bname(m.jnt_bodyid[jid]))
                elif str(j) in self._free:
                    out.append(str(j))
            return out

        cands = None
        listed = meta.get("objects") if isinstance(meta.get("objects"), (list, tuple)) else []
        if env == "put_fruit_on_plate":
            for o in listed:
                add(o["name"], _words(o["category"]))
            cands = [meta.get("target_object")]
        elif env in ("grab_specific_object_from_clutter", "put_relative"):
            for o in listed:
                add(o["name"], _words(o.get("label") or o["category"]))
            cands = [meta.get("target_object") if env.startswith("grab") else meta.get("mover_object")]
        elif env in ("put_plastic_bottles_in_bin", "throw_plastic_bottles_in_bin"):
            for n in present:
                if re.fullmatch(r"bottle_\d+", n):
                    add(n, "plastic bottle")
        elif env in ("turn_mug_right_side_up", "hang_mug_on_mug_rack"):
            for n, b in present.items():
                if re.fullmatch(r"mug_\d+", n):
                    down = float(data.xmat[b].reshape(3, 3)[2, 2]) < -0.9
                    add(n, "mug", state="upside-down" if down else None)
        elif env == "sort_lego_blocks":
            for n in present:
                k = re.fullmatch(r"(red|yellow|blue)_lego_\d+", n)
                if k:
                    add(n, f"{k.group(1)} lego block", fixed_color=True)
            cands = joint_bodies(meta.get("active_object_joints")) or None
        elif env == "sort_nuts_and_bolts":
            for n in present:
                k = re.fullmatch(r"(nut|bolt)_\d+", n)
                if k:
                    add(n, k.group(1))
            cands = joint_bodies(meta.get("active_object_joints")) or None
        elif env == "set_up_chess_pieces_on_board":
            for n in present:
                k = re.fullmatch(r"(black|white)_(pawn|rook|knight|bishop|queen|king)_\d+", n)
                if k:
                    lying = float(data.xmat[present[n]].reshape(3, 3)[2, 2]) < 0.5
                    add(n, f"{k.group(1)} {k.group(2)}", fixed_color=True, lying=lying)
            cands = joint_bodies(meta.get("target_joints")) or None
        elif env in ("load_plates_into_dish_rack", "stack_plates", "unstack_plates"):
            for n in present:
                if re.fullmatch(r"plate(_\d+)?", n):
                    add(n, "plate")
        elif env == "hang_headphones":
            add("headset", "headphones", plural=True)
        elif env == "count_into_opaque_box":
            for o in listed:
                add(o["name"], " ".join(_words(o[k]) for k in ("size", "color", "shape") if o.get(k)), fixed_color=True)
            cands = [n for n in (meta.get("eligible_objects") or []) if n in present] or None
        elif env == "wipe_whiteboard":
            add("duster", "eraser")
        elif env == "sweep_away_paper_scraps_from_table":
            add("brush", "brush")
        elif env == "conveyor_pick":
            for o in listed:
                for n in joint_bodies([o.get("joint")]):
                    add(n, _words(o["category"]))
        elif env == "inhand_transfer_item_to_other_side":
            add("task_object", _words(meta.get("category") or "item"))
        elif env == "pouring":
            vessels = [n for n in present if re.fullmatch(r"(mug|cup)_\d+", n)]
            beads = [b for n, b in present.items() if n.startswith("bead_")]
            inside = {}
            for n in vessels:
                lo, hi = self._hull(present[n]).aabb(data)
                cnt = 0
                for b in beads:
                    blo, bhi = self._hull(b).aabb(data)
                    c = 0.5 * (blo + bhi)
                    cnt += bool(np.all(c[:2] >= lo[:2]) and np.all(c[:2] <= hi[:2]) and lo[2] - 0.005 <= c[2] <= hi[2] + 0.03)
                inside[n] = cnt
            full = [n for n in vessels if beads and inside[n] >= max(1, len(beads) // 2)]
            for n in vessels:
                if n in full:
                    add(n, "cup filled with beads", noun="cup", post="filled with beads")
                else:
                    add(n, "empty cup", noun="cup")
            cands = full
        if not objs:  # unknown task: every free object that is not a receptacle, described only as "object"
            for n in present:
                if not any(w in n.lower() for w in ("bin", "box", "tray", "rack", "board", "stand", "basket") + self.exclude):
                    add(n, "object")
            notes.append("no object catalogue for this task")
        if cands is not None:
            names = {o["name"] for o in objs}
            cands = [c for c in cands if c in names]
        return objs, cands, notes

    def _locate(self, env: str, objs: list[dict[str, Any]], data) -> None:
        """Fill centre, extent and where each object starts (fixture or table side)."""
        m = self.model
        fixtures = []
        for body, clause, off, moving in FIXTURES.get(env, ()):
            geoms = self._subtree_geoms(body)
            h = _Hull(m, geoms) if geoms else None
            if h is None or not h.parts:
                continue
            lo, hi = h.aabb(data)
            color = ""
            if "{color}" in clause:
                rgba = self._meta.get("tray_color")
                c = color_name(rgba) if isinstance(rgba, (list, tuple)) and len(rgba) >= 3 else None
                color = f"{c} " if c else ""
            fixtures.append((body, clause.format(color=color), off, moving, lo, hi))
        for o in objs:
            lo, hi = self._hull(o["body"]).aabb(data)
            c = 0.5 * (lo + hi)
            o.update(lo=lo, hi=hi, c=c, where=None)
            for body, clause, off, moving, flo, fhi in fixtures:
                if o["name"] == body:
                    continue
                if (flo[0] + 0.005 <= c[0] <= fhi[0] - 0.005 and flo[1] + 0.005 <= c[1] <= fhi[1] - 0.005
                        and flo[2] - 0.01 <= lo[2] <= fhi[2] + 0.02):
                    o.update(where=body, clause=clause, off=off, moving=moving)
                    break
            if o["where"] is None:
                side = "left" if c[1] >= SIDE_Y else "right" if c[1] <= -SIDE_Y else "middle"
                o.update(where=side, off="off the table", moving=False,
                         clause="in the middle of the table" if side == "middle" else f"on the {side} side of the table")
            if o.get("lying") and o["where"] != "tin_box":
                o["state"] = "knocked-over"
        if env == "unstack_plates":  # a plate resting on another plate, with none on it, is the top of the stack
            for o in objs:
                near = [p for p in objs if p is not o and float(np.hypot(*(p["c"][:2] - o["c"][:2]))) < 0.06]
                below = [p for p in near if p["lo"][2] < o["lo"][2] - 0.003]
                above = [p for p in near if p["lo"][2] > o["lo"][2] + 0.003]
                o["stack_top"] = bool(below) and not above

    def _lookalikes(self, t: dict[str, Any], objs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for o in objs:
            if o is t or o["key"] != t["key"] or o.get("state") != t.get("state"):
                continue
            if o["where"] == t["where"]:
                out.append(o)
            elif t["where"] in SIDES and o["where"] in SIDES:
                y = float(o["c"][1])  # near a side boundary: could be read as being on the target's side
                near = {"left": y >= SIDE_Y - SIDE_TOL, "right": y <= -SIDE_Y + SIDE_TOL,
                        "middle": abs(y) <= SIDE_Y + SIDE_TOL}[t["where"]]
                if near:
                    out.append(o)
        return out

    def _single_out(self, t: dict[str, Any], objs: list[dict[str, Any]]) -> tuple[str | None, float, int]:
        """-> (the word that singles the target out among its look-alikes, its margin, number of look-alikes);
        margin is inf when nothing else matches the description."""
        others = self._lookalikes(t, objs)
        if t.get("stack_top"):  # "the top plate of the stack": only another stack's top plate competes
            others = [o for o in others if o.get("stack_top")]
            return ("top", float("inf"), 0) if not others else ("top", 0.0, len(others))
        if not others:
            return None, float("inf"), 0
        tc, tlo, thi = t["c"], t["lo"], t["hi"]
        c = np.array([o["c"] for o in others])
        lo = np.array([o["lo"] for o in others])
        hi = np.array([o["hi"] for o in others])
        # (separation of the centres, gap between the whole extents) per word
        sep = {"front": (c[:, 0].min() - tc[0], lo[:, 0].min() - thi[0]), "rear": (tc[0] - c[:, 0].max(), tlo[0] - hi[:, 0].max()),
               "left": (tc[1] - c[:, 1].max(), tlo[1] - hi[:, 1].max()), "right": (c[:, 1].min() - tc[1], lo[:, 1].min() - thi[1])}
        # effective margin: >= MARGIN only when the centres are MARGIN apart and the extents do not overlap
        margins = {w: float(min(cm, MARGIN + gap - GAP)) for w, (cm, gap) in sep.items()}
        word = max(margins, key=margins.get)
        return word, margins[word], len(others)

    def _resolve(self, data) -> None:
        env = self.spec.name.removesuffix("__pick")
        present = self._present(data)
        objs, cands, notes = self._catalog(env, data, present)
        self._locate(env, objs, data)
        by_name = {o["name"]: o for o in objs}
        pool = [by_name[c] for c in cands] if cands is not None else list(objs)
        if env == "unstack_plates":
            tops = [o for o in pool if o.get("stack_top")]
            if tops:
                pool = tops
            else:
                notes.append("no plate rests on another plate at reset")
        forced = self._override.get("target")
        if forced is not None:
            pool = [by_name[forced]] if forced in by_name else []
            if not pool and forced in present:   # probe on an object outside the catalogue
                o = dict(body=present[forced], name=forced, key="object")
                self._locate(env, [o], data)
                objs.append(o)
                by_name[forced] = o
                pool = [o]
        if not pool:
            self._spec = {"env": self.spec.name, "title": TITLES.get(env, env), "instruction": "", "valid": False,
                          "unambiguous": False, "arm": "", "target": "", "accepted": [],
                          "notes": notes + ["no target object at reset"], "seed": self._seed}
            self._target = None
            return
        scored = [(o, *self._single_out(o, objs)) for o in sorted(pool, key=lambda o: o["name"])]
        good = [s for s in scored if s[2] >= MARGIN]
        rng = np.random.default_rng([abs(int(self._seed or 0)), 20261114])
        if good:
            t, word, margin, nlook = good[int(rng.integers(len(good)))]
            accepted = [t]
        else:  # no candidate can be singled out: no position word, and every object the description fits is accepted
            t = scored[int(rng.integers(len(scored)))][0]
            word, margin, nlook = None, 0.0, len(self._lookalikes(t, objs))
            accepted = [t] + sorted(self._lookalikes(t, objs), key=lambda o: o["name"])
            if t.get("stack_top"):
                word, accepted = "top", [t] + [o for o in accepted[1:] if o.get("stack_top")]
            notes.append("no candidate can be singled out by a position word: every object the description fits is accepted")
        y = float(t["c"][1])
        arm = "left" if y >= 0 else "right"
        belt_vy = self._meta.get("belt_speed_y") if t.get("moving") else None
        if isinstance(belt_vy, (int, float)) and belt_vy != 0:
            arm = "left" if belt_vy > 0 else "right"
            notes.append("moving target: the arm the belt carries it to")
        arm = self._override.get("arm") or arm
        color = None
        if not t.get("fixed_color"):
            vis = [g for g in self._body_geoms.get(t["body"], [])
                   if self.model.geom_contype[g] == 0 and self.model.geom_conaffinity[g] == 0]
            try:
                color = _Albedo(self.model).name(vis or self._body_geoms.get(t["body"], []), data)
            except Exception as e:  # noqa: BLE001  (the colour word is optional; never fail a reset on it)
                notes.append(f"colour not measured: {type(e).__name__}: {e}")
            if color and color in t["key"].split():
                color = None
            if len(accepted) > 1:
                color = None  # the description has to fit every accepted object
        noun = t.get("noun") or t["key"]
        if t.get("stack_top"):
            phrase = " ".join(x for x in ("top", color, "plate of the stack of plates", t["clause"]) if x)
            off = "off the stack"
        else:
            phrase = " ".join(x for x in (word, t.get("state"), color, noun, t.get("post"), t["clause"]) if x)
            off = t["off"]
        pron = "them" if t.get("plural") else "it"
        instruction = f"Move the {arm} arm to the {phrase} and grasp {pron}, then lift {pron} {off}."
        contents = []
        for a in accepted:
            lo, hi = a["lo"], a["hi"]
            for n, b in present.items():
                if b == a["body"] or n in contents:
                    continue
                blo, bhi = self._hull(b).aabb(data)
                c = 0.5 * (blo + bhi)
                if (np.all(c[:2] >= lo[:2]) and np.all(c[:2] <= hi[:2]) and lo[2] - 0.005 <= c[2] <= hi[2] + 0.03
                        and bhi[2] - blo[2] < 0.6 * (hi[2] - lo[2])):
                    contents.append(n)
        if self._override.get("contents") is False:  # probes: nothing counts as carried by the target
            contents = []
        lo, hi = t["lo"], t["hi"]
        self._target = int(t["body"])
        self._accepted = [int(a["body"]) for a in accepted]
        self._carried = {present[n] for n in contents}
        self._arm_bits = (1, 2) if arm == "left" else (4, 8)
        self._other_bits = (4, 8) if arm == "left" else (1, 2)
        self._z0 = {b: self._hull(b).bottom(data) for b in present.values()}
        self._zref = {b: float(self._z0[b]) for b in self._accepted}
        self._p0 = {b: np.array(data.xpos[b]) for b in present.values()}
        skip = {a["name"] for a in accepted} | set(contents)
        self._watch = [b for n, b in present.items() if n not in skip and not by_name.get(n, {}).get("moving")]
        self._spec = {
            "env": self.spec.name, "title": TITLES.get(env, env), "instruction": instruction, "valid": True,
            "unambiguous": bool(len(accepted) == 1), "arm": arm, "target": t["name"],
            "accepted": [a["name"] for a in accepted],
            "identity": t["key"], "color": color, "state": t.get("state"), "position_word": word,
            "position_margin_m": None if not np.isfinite(margin) else round(float(margin), 4),
            "lookalikes": int(nlook), "candidates": len(pool), "singled_out_candidates": len(good),
            "where": t["where"], "clause": t["clause"], "target_xy": [round(float(t["c"][0]), 4), round(y, 4)],
            "target_lo": [round(float(v), 4) for v in lo], "target_hi": [round(float(v), 4) for v in hi],
            "reset_bottom_z": round(float(self._z0[self._target]), 4), "lift_m": self.lift_m, "hold_s": self.hold_s,
            "contents": contents, "seed": self._seed, "notes": notes,
        }

    # ---- the check -----------------------------------------------------------------------------------------------
    def _contacts(self, data) -> tuple[dict[int, int], dict[int, set[int]]]:
        """-> (free object -> bit mask of the finger groups touching it,
               free object -> what else touches it: SCENE, LEFT_ARM, RIGHT_ARM or another free object's body id)."""
        n = int(data.ncon)
        fingers: dict[int, int] = {}
        partners: dict[int, set[int]] = {}
        if n == 0:
            return fingers, partners
        con = data.contact
        if hasattr(con, "geom"):
            pair = np.asarray(con.geom, dtype=np.int64).reshape(-1, 2)[:n]
            g1, g2 = pair[:, 0], pair[:, 1]
        else:
            g1, g2 = np.asarray(con.geom1, dtype=np.int64)[:n], np.asarray(con.geom2, dtype=np.int64)[:n]
        keep = np.asarray(con.dist)[:n] <= 1e-3
        for a, b in ((g1, g2), (g2, g1)):
            oa, ob = self._geom_obj[a], self._geom_obj[b]
            sel = keep & (self._geom_code[a] > 0) & (ob >= 0)
            for code, obj in zip(self._geom_code[a][sel], ob[sel]):
                fingers[int(obj)] = fingers.get(int(obj), 0) | int(code)
            sel = keep & (oa >= 0) & (ob != oa)
            who = np.where(ob >= 0, ob, np.where(self._geom_arm[b] == 1, LEFT_ARM, np.where(self._geom_arm[b] == 2, RIGHT_ARM, SCENE)))
            for obj, w in zip(oa[sel], who[sel]):
                partners.setdefault(int(obj), set()).add(int(w))
        return fingers, partners

    def _touch_table(self, data) -> dict[int, int]:
        """free object -> bit mask of the finger groups touching it."""
        return self._contacts(data)[0]

    def _held_clear(self, body: int, arm_bits: tuple[int, int], fingers: dict[int, int],
                    partners: dict[int, set[int]]) -> str:
        """What keeps ``body`` from being off its support in ``arm``'s grasp ("" when nothing does): it may touch only
        that arm, what it carries (its contents at reset), and objects the same gripper pinches."""
        mine = LEFT_ARM if arm_bits == (1, 2) else RIGHT_ARM
        for p in sorted(partners.get(body, ())):
            if p == mine or p in self._carried:
                continue
            if p >= 0 and fingers.get(p, 0) & arm_bits[0] and fingers.get(p, 0) & arm_bits[1]:
                continue
            return "the table or a fixed part of the scene" if p == SCENE else "the other arm" if p < 0 else self._bname(p)
        return ""

    def pinches(self, data) -> dict[str, list[str]]:
        """arm -> names of the free objects both of its fingers touch."""
        table = self._touch_table(data)
        return {arm: [self._bname(b) for b, bits in table.items() if bits & lo and bits & hi]
                for arm, (lo, hi) in (("left", (1, 2)), ("right", (4, 8)))}

    def _tick(self, data) -> float:
        t, key = float(data.time), hash(np.asarray(data.qpos).tobytes())
        if self._last_time is None:
            self._clock = 0.0
        elif t > self._last_time + 1e-9:
            self._clock += t - self._last_time
        elif t < self._last_time - 1e-9 or key != self._last_key:
            self._clock += self._ctrl_dt  # a new state without sim time: one control step of a replayed trajectory
        self._last_time, self._last_key = t, key
        return self._clock

    def _score(self, data, *, with_velocity):
        if self._spec is None:
            self._resolve(data)
        now = self._tick(data)
        spec = self._spec
        if self._target is None:
            return 0.0, False, {"valid": False, "instruction": "", "spec": json.dumps(spec)}
        table, partners = self._contacts(data)
        both = lambda bits, pair: bool(bits & pair[0]) and bool(bits & pair[1])
        # the accepted object the designated arm does best on (pinched first, then lift); usually there is one
        best, wrong_arm = None, False
        for b in self._accepted:
            bits = table.get(b, 0)
            bottom = self._hull(b).bottom(data)
            if bits == 0 and bottom < self._zref[b]:
                self._zref[b] = float(bottom)  # it rests lower than before, untouched: lifts are measured from here
            lift = float(bottom - self._zref[b])
            off = bool(bottom < TABLE_Z)
            pin, pin_other = both(bits, self._arm_bits), both(bits, self._other_bits)
            row = (pin, lift if pin else -1.0, b == self._target, b, lift, off, pin_other, bottom)
            if best is None or row[:3] > best[:3]:
                best = row
            wrong_arm |= bool(pin_other and not pin and lift >= self.lift_m)
        pinched, _, _, body, lift, off_table, pinched_other, bottom = best
        touching = self._held_clear(body, self._arm_bits, table, partners)
        ok = pinched and lift >= self.lift_m and not off_table and not touching
        if ok:
            if self._ok_since is None or self._ok_body != body:
                self._ok_since, self._ok_body = now, body
            held = now - self._ok_since
        else:
            self._ok_since, self._ok_body, held = None, None, 0.0
        success = bool(ok and held >= self.hold_s - 1e-6)
        progress = 0.0
        if pinched:
            progress = (0.3 + 0.4 * float(np.clip(lift / self.lift_m, 0.0, 1.0))
                        + 0.29 * float(np.clip(held / self.hold_s, 0.0, 1.0)))
        wrong_object = False
        for b, bits in table.items():
            if b not in self._zref and b in self._z0 and (both(bits, (1, 2)) or both(bits, (4, 8))):
                if self._hull(b).bottom(data) - self._z0[b] >= self.lift_m:
                    wrong_object = True
        disturbed = int(sum(float(np.linalg.norm(data.xpos[b] - self._p0[b])) > DISTURB_M for b in self._watch))
        t_off = bool(self._hull(self._target).bottom(data) < TABLE_Z) if body != self._target else off_table
        for k, v in (("wrong_arm", wrong_arm), ("wrong_object", wrong_object), ("target_off_table", t_off)):
            self._ever[k] |= v
        self._max_disturbed = max(self._max_disturbed, disturbed)
        if self.spec.name in ("count_into_opaque_box__pick", "put_fruit_on_plate__pick"):
            reward = float(success)
        else:
            reward = 1.0 if success else float(min(progress, 0.99))
        return reward, success, {
            "valid": True, "pinched": pinched, "pinched_other_arm": pinched_other, "lift_m": lift, "held_s": float(held),
            "rest_z": float(self._zref[body]), "object": self._bname(body), "clear": not touching, "touching": touching,
            "wrong_arm": wrong_arm, "wrong_object": wrong_object, "disturbed": disturbed, "target_off_table": t_off,
            "wrong_arm_ever": self._ever["wrong_arm"], "wrong_object_ever": self._ever["wrong_object"],
            "target_off_table_ever": self._ever["target_off_table"], "disturbed_max": self._max_disturbed,
            "failed": t_off, "targets": len(self._accepted),
            "instruction": spec["instruction"], "arm": spec["arm"], "target": spec["target"], "title": spec["title"],
            "spec": json.dumps(spec),
        }


__all__ = ["AbcPickEvaluator", "TITLES", "color_name", "color_codes"]

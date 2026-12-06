"""Render a record at rest and at the first value where a joint drives a part into another
(Articraft tolerances, allowances honoured), the colliding pair in red and blue.

    python render_blocked.py <record_dir> results/<record>.json out.png
"""
import json, sys, shutil, tempfile
from pathlib import Path
import numpy as np, mujoco
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "checker")]
import audit
from checker import _geom_mesh, _part_geoms
rec, res, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
ws = Path(tempfile.mkdtemp())
audit.compile_record(next(rec.glob("revisions/*/model.py")), ws)
xml = audit.to_mjcf(ws)
m = mujoco.MjModel.from_xml_path(str(xml)); d = mujoco.MjData(m)
names = audit.urdf_names(ws / "out" / "robot.urdf", m)
allow = json.loads((ws / "out" / "allowances.json").read_text()) if (ws / "out" / "allowances.json").exists() else {}
jn, j = next((k, v) for k, v in res["sweep"].items() if v.get("usable_fraction_lenient", 1) < 0.5)
jid = m.joint(jn).id; adr = m.jnt_qposadr[jid]; lo, hi = j["range"]
geoms = _part_geoms(m)
sub = set(); st = [int(m.jnt_bodyid[jid])]
while st:
    x = st.pop(); sub.add(x); st += [c for c in range(m.nbody) if m.body_parentid[c] == x and c != x]
def bad_at(q):
    d.qpos[:] = m.qpos0; d.qpos[adr] = q; mujoco.mj_forward(m, d)
    me = {g: _geom_mesh(m, d, g) for g in geoms}; r = []
    for a in geoms:
        if m.geom_bodyid[a] not in sub or me[a] is None: continue
        for b in geoms:
            if m.geom_bodyid[b] in sub or me[b] is None: continue
            v, e = audit._inter(me[a], me[b])
            if v > 500 and e > 5 and not audit._allowed(allow, m.body(int(m.geom_bodyid[a])).name, m.body(int(m.geom_bodyid[b])).name, names.get(a), names.get(b)):
                r.append((a, b, round(v), round(e, 1)))
    return r
rest = float(np.clip(m.qpos0[adr], lo, hi)); base = {(a, b) for a, b, *_ in bad_at(rest)}
hit = None
for end in (hi, lo):
    for q in np.linspace(rest, end, audit.STEPS + 1)[1:]:
        h = [x for x in bad_at(q) if (x[0], x[1]) not in base]
        if h: hit = (q, h); break
    if hit: break
q, h = hit; a, b = h[0][0], h[0][1]
print(jn, "range", lo, hi, "first blocked q", round(q, 3), "pairs", [(names.get(x), names.get(y), v, e) for x, y, v, e in h[:3]])
m.geom_rgba[:] = [0.75, 0.75, 0.75, 0.35]; m.geom_rgba[a] = [1, 0.1, 0.1, 1]; m.geom_rgba[b] = [0.1, 0.3, 1, 1]
m.vis.headlight.ambient[:] = 0.6; m.vis.headlight.diffuse[:] = 0.6
r = mujoco.Renderer(m, 480, 480); imgs = []
for qq in (rest, q):
    d.qpos[:] = m.qpos0; d.qpos[adr] = qq; mujoco.mj_forward(m, d)
    for az in (45, 135):
        cam = mujoco.MjvCamera(); cam.lookat[:] = d.xanchor[jid]
        ext = max(np.ptp(_geom_mesh(m, d, a).vertices, 0).max(), np.ptp(_geom_mesh(m, d, b).vertices, 0).max())
        cam.distance = 3.0 * ext; cam.azimuth = az; cam.elevation = -20
        r.update_scene(d, cam); imgs.append(r.render())
from PIL import Image, ImageDraw
im = Image.fromarray(np.concatenate(imgs, 1)); dr = ImageDraw.Draw(im)
dr.text((8, 8), f"{res['category']} / {jn}: left two = rest, right two = q={q:.2f} (range {lo:.2f}..{hi:.2f}); red {names.get(a)} vs blue {names.get(b)}", fill=(0, 0, 0))
im.save(out); shutil.rmtree(ws)

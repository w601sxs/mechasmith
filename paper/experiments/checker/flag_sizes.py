"""How big is each flag the checker raises? (calibration, app:checker)

    python flag_sizes.py <model.xml> [...]

For every split part: the gap between its pieces and each piece's volume. For every floating
part: its gap to the nearest part of its own body or its parent body. For every overlap: its
volume. A flag whose gap is a fraction of a millimetre is a tessellation or tolerance question; a
gap of several millimetres is a real gap in the model.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checker as C  # noqa: E402


def sizes(xml: str) -> dict:
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = C.geometry_checks(m, d, 0.2, 1.0)
    geoms = {m.geom(g).name or f"geom{g}": g for g in C._part_geoms(m)}
    meshes = {n: C._geom_mesh(m, d, g) for n, g in geoms.items()}
    out = {"model": Path(xml).stem, "split": [], "floating": [], "overlaps": [o["overlap_mm3"] for o in r["overlaps"]]}
    for s in r["split_parts"]:
        ps = C._pieces(meshes[s["geom"]], 0.0002)
        gaps = [min(C._closest(b, a.vertices), C._closest(a, b.vertices)) * 1000
                for a, b in itertools.combinations(ps, 2)]
        vol = sorted(abs(float(p.volume)) * 1e9 for p in ps)
        out["split"].append({"geom": s["geom"], "pieces": len(ps), "min_gap_mm": round(min(gaps), 2),
                             "smallest_piece_mm3": round(vol[0], 1), "largest_piece_mm3": round(vol[-1], 1)})
    for f in r["floating_parts"]:
        g = geoms[f["geom"]]
        b = m.geom_bodyid[g]
        near = [h for n, h in geoms.items() if h != g and (m.geom_bodyid[h] == b or m.geom_bodyid[h] == m.body_parentid[b])]
        gap = min((C._distance(meshes[f["geom"]], meshes[n]) for n, h in geoms.items() if h in near), default=np.inf)
        out["floating"].append({"geom": f["geom"], "body": f["body"], "gap_mm": round(float(gap) * 1000, 2)})
    return out


if __name__ == "__main__":
    for x in sys.argv[1:]:
        print(json.dumps(sizes(x)), flush=True)

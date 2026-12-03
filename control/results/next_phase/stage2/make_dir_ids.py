"""Write the D run-id lists (configs/next_phase/STAGE2_PLAN.md), keeping only runs whose status is complete."""
import json, sys
from pathlib import Path
R = Path("results/next_phase/runs")
out = Path("results/next_phase/stage2/direction")
lunar, hopper = [], []
for s in range(300, 310):
    for cell in ("c1.N", "c1.D1", "c1.Z", "c2.N", "c2.Z"):
        lunar.append(f"fu.np_A.lunar.tis_gae.L16.{cell}.s{s}")
    for cell in ("c1.N", "c1.Z"):
        lunar.append(f"fu.np_A.lunar.tis_gae_sc.L16.{cell}.s{s}")
for s in range(300, 305):
    for cell in ("c1.N", "c1.D1", "c1.Z"):
        hopper.append(f"fu.np_B.hopper.tis_gae.L4.{cell}.K16.s{s}")
def done(r):
    p = R / r / "status.json"
    return p.exists() and json.load(open(p))["state"] == "complete"
for name, ids in (("lunar", lunar), ("hopper", hopper)):
    ok = [r for r in ids if done(r)]
    (out / f"ids_{name}.txt").write_text("\n".join(ok) + ("\n" if ok else ""))
    print(name, len(ok), "of", len(ids), "complete")

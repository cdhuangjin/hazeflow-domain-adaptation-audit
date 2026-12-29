"""Cross-check recorded scalar examples in Sections 2.3 and 9.3 of the supplement."""
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
def get(name):
    return json.loads((root/name).read_bytes())
def rows(name):
    return [json.loads(z) for z in (root/"summaries"/(name+".jsonl")).read_bytes().splitlines()]
def flag(r):
    return r["df"] < -0.05 and r["db"] > 0

if not __debug__:
    raise SystemExit("Run without -O.")
scores = get("results/rtts512_per_image.json")
sat = get("examples/saturation.json")
for i, values in [(3,(.742,.579,.95,16.69,.150,.151)),(8,(.277,.214,13.11,25.28,.510,.384))]:
    B, A = [scores[f"rtts512_{key}/{i:03}.png"]["scores"] for key in ("baseline_n1","pure_s17")]
    s, t = [sat[key]["per_seed"][seed]["per_image"][i] for key,seed in (("baseline_n1","fixed"),("pure","17"))]
    assert (round(B["fade"],3),round(A["fade"],3),round(B["brisque"],2),
            round(A["brisque"],2),round(s,3),round(t,3)) == values
    assert flag(dict(df=A["fade"]-B["fade"], db=A["brisque"]-B["brisque"]))
    print("Pure-GT, seed 17, RTTS",i,"verified",values)
data = rows("waterloo")
tree = get("summaries/rules.json")["both"]
assert tree["features"] == ["df","db"]
for name, values in [("HSV_up_1",(-.0851,.7722,.87)), ("Lab_hue_neg_2",(-.0759,.0136,28.90)),
                     ("contrast_1",(-.1496,1.3086,1.89))]:
    r, = [r for r in data if r["name"]=="animal1-finchester_He09.png" and r["variant"]==name]
    assert (round(r["df"],4),round(r["db"],4),round(r["dh"],2)) == values
    assert flag(r) and tree["threshold"][1] < r["df"] <= tree["threshold"][3]
    print("Waterloo",name,"verified", values)
counts = Counter(r["op"] for r in rows("rtts") if flag(r))
assert counts == {"contrast":14,"hue_neg":2,"up":1}
print("RTTS controlled variants meeting the stricter rule", dict(counts))

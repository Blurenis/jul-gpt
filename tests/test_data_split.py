"""Small deterministic test; uses synthetic text only."""
import csv, json, tempfile
from pathlib import Path
from scripts.build_jul_split import main

def words(name):
    return " ".join(f"{name}{i}" for i in range(90))

def check():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        songs = [(str(i), "JuL", words(f"theme{i}")) for i in range(20)]
        songs[1] = ("1", "JuL", words("theme0") + " nouveau couplet")
        songs += [(str(100 + int(i)), "autre", lyrics) for i,_,lyrics in songs]
        fixture = tmp / "fixture.jsonl"
        fixture.write_text("".join(json.dumps(s)+"\n" for s in songs), encoding="utf-8")
        a,b = tmp/"a",tmp/"b"
        main(fixture,a)
        main(fixture,b)
        assert all(p.read_bytes() == (b/p.name).read_bytes() for p in a.iterdir())
        s = json.loads((a/"summary.json").read_text())
        assert s["jul_groups"] == 19 and s["target_pair_matches"] == 1
        assert s["external_matches"] == 20 and s["excluded_external_holdout"] == 4
        assert s["split_counts"] == {"train":16, "test":2, "validation":2}
        with (a/"jul_split.csv").open(newline="") as f:
            groups = {r["genius_id"]:r["group_id"] for r in csv.DictReader(f)}
        assert groups["0"] == groups["1"]
        print("OK : regroupement, exclusions et reproductibilité")

if __name__ == "__main__":
    check()

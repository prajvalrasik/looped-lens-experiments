"""Votes for the intermediate at each of the 48 visits: the plain logit lens against trained lenses.

The plain lens's top-10 tokens come from maps.py (activations/v1/lens_tops.pt). The trained lenses'
come from `train_lens.py cv` (activations/v1/lens_oof_h_r32.pt), where every question is read by a
lens trained without its task family. A readout votes for the intermediate when the first of its
ten tokens that names any option names the intermediate and nothing else. Writes
runs/per_visit.json, which make_figures.py plots.

    .venv/bin/python research/per_visit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from train_lens import ACTS, DATA, option_ids  # noqa: E402


def votes_right(tops: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
    """[n, 10] token ids -> [n] bool: does the first token that names an option name only the intermediate?"""
    hits = (tops[:, :, None, None] == options[:, None, :, :]).any(-1)  # [n, 10, 5]
    named = hits.any(-1)  # [n, 10]
    first = torch.where(named.any(-1), named.float().argmax(-1), torch.full((len(tops),), -1))
    ok = torch.zeros(len(tops), dtype=torch.bool)
    m = first >= 0
    ok[m] = hits[m, first[m], 0] & (hits[m, first[m]].sum(-1) == 1)
    return ok


def main() -> None:
    questions = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    order = {q["id"]: k for k, q in enumerate(questions)}
    trained = torch.load(ACTS / "lens_oof_h_r32.pt")
    assert trained["ids"] == [q["id"] for q in questions]
    saved = torch.load(ACTS / "lens_tops.pt")
    plain = torch.empty_like(trained["tops"])
    for i, qid in enumerate(saved["ids"]):
        plain[order[qid]] = saved["logit"][i]
    options = option_ids(questions)  # [n, 5, 8]: option 0 is the intermediate, -1 pads
    two_hop = torch.tensor([q["kind"] == "two_hop" for q in questions])

    rows = []
    for name, tops in (("plain", plain), ("trained", trained["tops"])):
        for visit in range(tops.shape[1]):
            ok = votes_right(tops[:, visit], options)
            rows.append({"lens": name, "visit": visit, "all": round(100 * ok.float().mean().item(), 2),
                         "two_hop": round(100 * ok[two_hop].float().mean().item(), 2)})
    out = HERE / "runs" / "per_visit.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")
    for name in ("plain", "trained"):
        line = " ".join(f"{r['visit']}:{r['two_hop']:.0f}" for r in rows if r["lens"] == name)
        print(f"{name:<8} two-hop votes by visit (%): {line}")
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()

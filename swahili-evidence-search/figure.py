"""Draw report/figure1.svg from screen_results/per_review.csv: the LLM's recall per review, English against Swahili."""
import csv
from pathlib import Path
here = Path(__file__).parent; R = {}
for r in csv.DictReader(open(here / "screen_results/per_review.csv")):
    if r["set"] == "llm_sample" and r["system"] == "llm": R.setdefault(r["review"], {})[r["condition"]] = float(r["r20"])
ks = sorted(R, key=lambda k: (R[k]["sw"] - R[k]["en"], k)); H, X0, X1, Y0 = 17, 170, 640, 46; x = lambda v: X0 + v * (X1 - X0); bottom = Y0 + H * len(ks)
EN, SW, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {bottom + 42}" font-family="Helvetica, Arial, sans-serif" font-size="11" role="img" aria-label="Recall per review for the LLM, English and Swahili questions">',
     f'<rect width="680" height="{bottom + 42}" fill="#ffffff"/>',
     f'<circle cx="{X0+5}" cy="16" r="5" fill="{EN}"/><text x="{X0+15}" y="20" fill="{INK}">English question</text><rect x="{X0+125}" y="11" width="10" height="10" rx="1.5" fill="{SW}"/><text x="{X0+141}" y="20" fill="{INK}">Swahili question</text>']
for v in (0, .25, .5, .75, 1): o.append(f'<line x1="{x(v)}" x2="{x(v)}" y1="{Y0-8}" y2="{bottom}" stroke="{GRID}"/><text x="{x(v)}" y="{bottom+15}" text-anchor="middle" fill="{MUTE}">{v:.2f}</text>')
for i, k in enumerate(ks):
    y = Y0 + H * i + 4; e, s = x(R[k]["en"]), x(R[k]["sw"]); name = k.replace("_", " ")
    o.append(f'<text x="{X0-10}" y="{y+4}" text-anchor="end" fill="{INK}">{name}</text><line x1="{e:.1f}" x2="{s:.1f}" y1="{y}" y2="{y}" stroke="#b5b5b5" stroke-width="2"/>')
    o.append(f'<rect x="{s-5:.1f}" y="{y-5}" width="10" height="10" rx="1.5" fill="{SW}" stroke="#fff" stroke-width="1.5"/><circle cx="{e:.1f}" cy="{y}" r="{5 if abs(e-s) > 3 else 3}" fill="{EN}" stroke="#fff" stroke-width="1"/>')
    if i < 3: o.append(f'<text x="{s-10:.1f}" y="{y+4}" text-anchor="end" fill="{MUTE}">{R[k]["sw"]:.2f}</text><text x="{e+9:.1f}" y="{y+4}" fill="{MUTE}">{R[k]["en"]:.2f}</text>')
o.append(f'<text x="{(X0+X1)/2}" y="{bottom+34}" text-anchor="middle" fill="{MUTE}">Recall in the top 20% of papers</text></svg>')
(here.parent / "report").mkdir(exist_ok=True); (here.parent / "report/figure1.svg").write_text("\n".join(o)); print("saved report/figure1.svg")

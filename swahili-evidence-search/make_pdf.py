"""Turn the report in ../README.md into a PDF (needs pandoc and Google Chrome)."""
import re, subprocess, tempfile
from pathlib import Path
root = Path(__file__).resolve().parent.parent; out = root / "report/Bellah_Ellam_Swahili_Evidence_Search.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"; REPO = "https://github.com/bellahellam/swahili_evidence_search/blob/HEAD/"
CSS = """@page{size:A4;margin:15mm 18mm 15mm;@bottom-center{content:counter(page);font:8pt Helvetica,Arial;color:#666}}
body{font:9.5pt/1.38 Helvetica,Arial,sans-serif;color:#191919;margin:0}h1{font-size:16.5pt;line-height:1.2;margin:0 0 5pt}h2{font-size:12.5pt;margin:13pt 0 4pt}h3{font-size:10.5pt;margin:9pt 0 3pt}
h2,h3{break-after:avoid}p{margin:0 0 5.5pt}ul,ol{margin:0 0 6pt;padding-left:16pt}li{margin-bottom:2.5pt}li p{margin:0}a{color:#1b64be;text-decoration:none}
table{border-collapse:collapse;width:100%;margin:3pt 0 8pt;font-size:8.8pt;break-inside:avoid}th,td{padding:2.5pt 5pt;border-bottom:.5pt solid #ccc}thead th{border-bottom:1pt solid #333}
p:has(+table){break-after:avoid}p:has(img){break-inside:avoid;break-after:avoid;margin:4pt 0 2pt;text-align:center}img{width:78%}#references+ol{font-size:8.2pt;line-height:1.32}p,li{orphans:3;widows:3}"""
md = (root / "README.md").read_text().split("<!-- repo-only")[0]
md = re.sub(r"\]\((swahili-evidence-search/[^)]+)\)", rf"]({REPO}\1)", md)
with tempfile.TemporaryDirectory() as t:
    html = Path(t) / "report.html"; body = subprocess.run(["pandoc", "-f", "gfm", "-t", "html"], input=md, capture_output=True, text=True, check=True).stdout
    body = body.replace('src="report/', f'src="{(root / "report").as_uri()}/'); title = re.search(r"^# (.+)$", md, re.M)[1]
    html.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="author" content="Bellah Ellam"><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>')
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={t}/profile", "--no-pdf-header-footer", "--allow-file-access-from-files", f"--print-to-pdf={out}", html.as_uri()], check=True, capture_output=True, timeout=60)
print(f"saved {out.relative_to(root)}, {out.stat().st_size/1000:.0f} KB")

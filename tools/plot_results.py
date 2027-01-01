"""Render an SVG chart from the archived comparison CSV (stdlib only)."""
from pathlib import Path
import csv, html
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/"results/汇总.csv").open(encoding="utf-8-sig")))
colors={"GitHub_3.0":"#1976d2","local_02":"#d97706","local_12000":"#b45309"}
labels={"GitHub_3.0":"Official 3.0","local_02":"Local 02","local_12000":"Local 12000"}
w,h=1000,440
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title"><title id="title">Archived MuJoCo policy comparison</title>',
'<rect width="1000" height="440" rx="22" fill="#f8fafc"/><g font-family="Arial,sans-serif" fill="#172033">',
'<text x="35" y="42" font-size="26" font-weight="bold">Offline policy comparison · TienKung 3.0</text>',
'<text x="35" y="65" font-size="14" fill="#52617a">20 s horizon · Two command speeds · No real-robot performance claim</text>']
def txt(x,y,t,s=13,fill="#172033",anchor="start"):
 svg.append(f'<text x="{x}" y="{y}" font-size="{s}" fill="{fill}" text-anchor="{anchor}">{html.escape(str(t))}</text>')
for panel,(metric,title,maximum) in enumerate([("持续时间s","Simulation duration (s)",20),("最低骨盆高度m","Minimum pelvis height (m)",1.1)]):
 x=panel*495+35; y=98; chartx=x+130
 txt(x,y,title,18)
 for i,row in enumerate(rows):
  yy=y+36+i*44
  v=float(row[metric]); wi=v/maximum*275
  txt(x,yy+13,labels[row["模型"]]+" / "+row["指令m/s"],12)
  svg.append(f'<rect x="{chartx}" y="{yy}" width="275" height="18" rx="4" fill="#e2e8f0"/><rect x="{chartx}" y="{yy}" width="{wi:.2f}" height="18" rx="4" fill="{colors[row["模型"]]}"/>')
  txt(chartx+284,yy+13,f"{v:.2f}",12)
 if panel==1:
  th=chartx+.5/maximum*275
  svg.append(f'<path d="M{th:.2f} {y+28} V{y+36+5*44+22}" stroke="#dc2626" stroke-dasharray="4 4"/>')
  txt(th,y+305,"0.5 m instability cutoff",11,"#b91c1c","middle")
txt(35,420,"Source: archived 2026-12-13 comparison CSV · local policies failed under this configuration.",13,"#52617a")
svg.append("</g></svg>")
(root/"results"/"comparison.svg").write_text("".join(svg),encoding="utf-8")

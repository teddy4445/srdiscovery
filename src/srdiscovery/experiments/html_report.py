"""Self-contained interactive HTML study report (no network, no external assets).

Tables sort on header click and filter by a text box; the recovery chart is inline
SVG. Everything is computed from the same rows as ``report.md``.
"""

from __future__ import annotations

import html
import json

CSS = """
body{font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;margin:24px auto;max-width:1200px;
padding:0 16px;color:#1d2433;background:#fff}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}
.meta{color:#5b6475;margin-bottom:12px}
input.f{padding:6px 8px;border:1px solid #c9ced8;border-radius:6px;width:280px;margin:4px 0 8px}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{border-bottom:1px solid #e4e7ed;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f4f6f9;cursor:pointer;position:sticky;top:0;user-select:none}
th:hover{background:#e9edf3}td.n{text-align:right;font-variant-numeric:tabular-nums}
tr.failed td,tr.timed_out td{background:#fff4f2}
.wrap{max-height:520px;overflow:auto;border:1px solid #e4e7ed;border-radius:8px}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace}
.note{color:#5b6475;font-size:12.5px;margin:6px 0}
@media (prefers-color-scheme:dark){body{background:#14171c;color:#e3e6eb}
th{background:#1f242c}th:hover{background:#28303a}td,th{border-color:#2c333d}
.wrap{border-color:#2c333d}tr.failed td,tr.timed_out td{background:#3a2422}
input.f{background:#1f242c;color:#e3e6eb;border-color:#3a424e}.meta,.note{color:#9aa3b2}}
"""

JS = """
function num(v){const x=parseFloat(v);return isNaN(x)?null:x}
document.querySelectorAll('table.s').forEach(t=>{
 t.querySelectorAll('th').forEach((th,i)=>{th.addEventListener('click',()=>{
  const b=t.tBodies[0],rows=[...b.rows],asc=th.dataset.asc!=='1';
  t.querySelectorAll('th').forEach(h=>h.dataset.asc='');th.dataset.asc=asc?'1':'0';
  rows.sort((r1,r2)=>{const a=r1.cells[i].textContent,c=r2.cells[i].textContent,
   x=num(a),y=num(c);let d=(x!==null&&y!==null)?x-y:a.localeCompare(c);return asc?d:-d});
  rows.forEach(r=>b.appendChild(r))})})});
document.querySelectorAll('input.f').forEach(inp=>{inp.addEventListener('input',()=>{
 const q=inp.value.toLowerCase(),t=document.getElementById(inp.dataset.t);
 [...t.tBodies[0].rows].forEach(r=>{r.style.display=r.textContent.toLowerCase().includes(q)?'':'none'})})});
"""


def _cell(v) -> str:
    if v is None:
        return '<td class="n">n/a</td>'
    if isinstance(v, float):
        return f'<td class="n">{v:.4g}</td>'
    if isinstance(v, int):
        return f'<td class="n">{v}</td>'
    s = html.escape(str(v))
    return f"<td><code>{s}</code></td>" if "=" in s and len(s) > 12 else f"<td>{s}</td>"


def table(tid: str, header: list[str], rows: list[list], *, status_col: int | None = None,
          filterable: bool = True) -> str:
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in header)
    body = []
    for r in rows:
        cls = f' class="{html.escape(str(r[status_col]))}"' if status_col is not None else ""
        body.append(f"<tr{cls}>" + "".join(_cell(v) for v in r) + "</tr>")
    f = (f'<input class="f" data-t="{tid}" placeholder="filter rows…" aria-label="filter">'
         if filterable else "")
    return (f'{f}<div class="wrap"><table class="s" id="{tid}"><thead><tr>{h}</tr></thead>'
            f"<tbody>{''.join(body)}</tbody></table></div>")


def recovery_svg(labels: list[str], fractions: list[float]) -> str:
    if not labels:
        return ""
    bh, gap, lw, w = 18, 6, 360, 260
    hgt = len(labels) * (bh + gap) + 24
    parts = [f'<svg role="img" aria-label="structure recovery rate by condition" '
             f'viewBox="0 0 {lw + w + 60} {hgt}" width="100%" style="max-width:720px">']
    for i, (lab, fr) in enumerate(zip(labels, fractions)):
        y = i * (bh + gap)
        parts.append(f'<text x="{lw - 6}" y="{y + 13}" text-anchor="end" font-size="11" '
                     f'fill="currentColor">{html.escape(lab[:60])}</text>')
        parts.append(f'<rect x="{lw}" y="{y}" width="{w}" height="{bh}" fill="#8881" />')
        parts.append(f'<rect x="{lw}" y="{y}" width="{w * fr:.1f}" height="{bh}" fill="#3b6fd8">'
                     f"<title>{html.escape(lab)}: {fr:.0%}</title></rect>")
        parts.append(f'<text x="{lw + w + 6}" y="{y + 13}" font-size="11" '
                     f'fill="currentColor">{fr:.0%}</text>')
    parts.append(f'<text x="{lw}" y="{hgt - 4}" font-size="11" fill="currentColor">'
                 "structure recovery rate (failures count as not recovered)</text></svg>")
    return "".join(parts)


def render(*, title: str, meta: str, sections: list[tuple[str, str]], data: dict) -> str:
    body = "".join(f"<h2>{html.escape(h)}</h2>{c}" for h, c in sections)
    payload = html.escape(json.dumps(data, default=str), quote=False)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"
            f"<h1>{html.escape(title)}</h1><div class=\"meta\">{meta}</div>{body}"
            f'<script type="application/json" id="report-data">{payload}</script>'
            f"<script>{JS}</script></body></html>")

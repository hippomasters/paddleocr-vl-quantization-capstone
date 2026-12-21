"""Build docs/images/results.svg from the evidence files in this repository.

Run from the repository root: python docs/images/build_results_figure.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
hashes = json.loads((ROOT / "config/checkpoint_hashes.json").read_text())
VARIANTS = [
    ("BF16", "Original model", "#9aa5b5"),
    ("W8A16", "GPTQ 8-bit", "#5ec4b6"),
    ("W4A16", "GPTQ 4-bit", "#f2b45a"),
]
rows = []
for name, label, color in VARIANTS:
    s = json.loads((ROOT / f"evidence/official_scores/c24_{name}_summary.json").read_text())
    size = hashes["variants"][name]["expected_files"]["model.safetensors"]["bytes"]
    rows.append(dict(name=name, label=label, color=color, size=size, **s))

base = rows[0]
W, H = 960, 430
FONT = "'Segoe UI', Helvetica, Arial, sans-serif"
INK, MUTED, FAINT, LINE, BG = "#e8edf4", "#8b96a8", "#5d6878", "#2a3342", "#10151d"

w8 = rows[1]
smaller = 1 - w8["size"] / base["size"]
out = []
a = out.append
a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
  f'font-family="{FONT}" role="img" aria-labelledby="t d">')
a('<title id="t">GPTQ results on OmniDocBench v1.6</title>')
a(f'<desc id="d">On all 1,651 OmniDocBench v1.6 pages, the 8-bit GPTQ model scored '
  f'{w8["overall"]:.2f} against {base["overall"]:.2f} for the original, with a '
  f'{smaller:.0%} smaller weights file. The 4-bit model scored {rows[2]["overall"]:.2f}.</desc>')
a(f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="14" fill="{BG}" stroke="{LINE}"/>')
a(f'<text x="32" y="52" fill="{INK}" font-size="24" font-weight="600">'
  f'8-bit weights keep the score with a {smaller:.0%} smaller file</text>')
a(f'<text x="32" y="80" fill="{MUTED}" font-size="15">PaddleOCR-VL-1.6 on all 1,651 OmniDocBench v1.6 pages, '
  f'official evaluator, 24 concurrent region requests</text>')

# column headers
cx_size, cx_score, cx_sub = 200, 520, 650
subs = [("text", "Text"), ("tables", "Tables"), ("formulas", "Formulas"), ("reading_order", "Reading order")]
sub_x = [cx_sub + i * 76 for i in range(4)]
hy = 128
a(f'<text x="{cx_size}" y="{hy}" fill="{MUTED}" font-size="14">Weights file</text>')
a(f'<text x="{cx_score}" y="{hy}" fill="{MUTED}" font-size="14">Overall score</text>')
for (k, lab), x in zip(subs, sub_x):
    a(f'<text x="{x + 66}" y="{hy}" fill="{MUTED}" font-size="14" text-anchor="end">{lab if k != "reading_order" else "Order"}</text>')
a(f'<line x1="32" y1="{hy + 14}" x2="{W - 32}" y2="{hy + 14}" stroke="{LINE}"/>')

bar_max = 250
for i, r in enumerate(rows):
    y = 186 + i * 78
    a(f'<circle cx="40" cy="{y - 6}" r="6" fill="{r["color"]}"/>')
    a(f'<text x="56" y="{y}" fill="{INK}" font-size="18" font-weight="600">{r["name"]}</text>')
    a(f'<text x="56" y="{y + 22}" fill="{MUTED}" font-size="14">{r["label"]}</text>')
    bw = bar_max * r["size"] / base["size"]
    a(f'<rect x="{cx_size}" y="{y - 18}" width="{bar_max}" height="26" rx="5" fill="#1a212c"/>')
    a(f'<rect x="{cx_size}" y="{y - 18}" width="{bw:.1f}" height="26" rx="5" fill="{r["color"]}" fill-opacity="0.85"/>')
    gb = r["size"] / 1e9
    note = "" if i == 0 else f'  −{1 - r["size"] / base["size"]:.0%}'
    a(f'<text x="{cx_size}" y="{y + 30}" fill="{MUTED}" font-size="14" style="font-variant-numeric:tabular-nums">'
      f'{gb:.2f} GB{note}</text>')
    a(f'<text x="{cx_score}" y="{y + 4}" fill="{INK}" font-size="30" font-weight="600" style="font-variant-numeric:tabular-nums">'
      f'{r["overall"]:.2f}</text>')
    if i:
        d = r["overall"] - base["overall"]
        a(f'<text x="{cx_score}" y="{y + 28}" fill="{MUTED}" font-size="14" style="font-variant-numeric:tabular-nums">'
          f'{d:+.2f} vs original</text>')
    for (k, _), x in zip(subs, sub_x):
        v = r[k]
        fill = INK if i == 0 or abs(v - base[k]) < 1 else r["color"]
        a(f'<text x="{x + 66}" y="{y + 2}" fill="{fill}" font-size="16" text-anchor="end" style="font-variant-numeric:tabular-nums">{v:.1f}</text>')
    if i < 2:
        a(f'<line x1="32" y1="{y + 44}" x2="{W - 32}" y2="{y + 44}" stroke="{LINE}" stroke-opacity="0.6"/>')

a(f'<text x="32" y="{H - 24}" fill="{MUTED}" font-size="13">Scores 0–100, higher is better. A coloured sub-score differs from the '
  f'original by 1 point or more. Source: evidence/official_scores/.</text>')
a('</svg>')
(ROOT / "docs/images/results.svg").write_text("\n".join(out) + "\n")
print("wrote docs/images/results.svg")

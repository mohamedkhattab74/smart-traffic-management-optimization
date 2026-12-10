"""Small deterministic SVG renderer for simulator traces."""

from html import escape


def trace_svg(row: dict, width: int = 760, height: int = 300) -> str:
    """Render an intersection frame using escaped, self-contained SVG markup."""
    road = "#263445"
    lanes = [int(row.get(f"queue_{i}", 0)) for i in range(8)]
    phase = int(row.get("phase", 0))
    x0, y0 = width // 2, height // 2
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Traffic intersection at second {int(row.get("t",0))}">',
             '<rect width="100%" height="100%" fill="#111827"/>',
             f'<rect x="0" y="{y0-52}" width="{width}" height="104" fill="{road}"/>',
             f'<rect x="{x0-58}" y="0" width="116" height="{height}" fill="{road}"/>',
             f'<path d="M0 {y0}H{width} M{x0} 0V{height}" stroke="#d1d5db" stroke-width="2" stroke-dasharray="16 12"/>']
    # Four approach queue meters; their labels include counts, not color alone.
    locations = [(x0-100, y0-68, "N"), (x0+68, y0-100, "E"), (x0+100, y0+68, "S"), (x0-168, y0+100, "W")]
    for p, (x, y, label) in enumerate(locations):
        count = lanes[p * 2] + lanes[p * 2 + 1]
        active = p == phase and row.get("state") == "GREEN"
        color = "#35c9e8" if active else "#64748b"
        parts.append(f'<rect x="{x}" y="{y}" width="100" height="32" rx="6" fill="{color}"/>')
        parts.append(f'<text x="{x+50}" y="{y+21}" text-anchor="middle" fill="white" font-size="14">{escape(label)} · {count} queued</text>')
    parts.append(f'<text x="16" y="24" fill="white" font-size="15">t={int(row.get("t",0))}s · {escape(str(row.get("state","")))} · phase {phase}</text>')
    parts.append("</svg>")
    return "".join(parts)

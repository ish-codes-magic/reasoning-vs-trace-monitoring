"""Small SVG chart helpers for the report figures (no plotting library)."""
from xml.sax.saxutils import escape
import math

FONT = 'font-family="Helvetica, Arial, sans-serif"'
C = {"weak": "#E69F00", "strong": "#0072B2", "grey": "#9a9a9a"}
BANDS = ["#d9ead3", "#a8d08d", "#ffd966", "#f4a261", "#c0392b"]


def ticks(lo, hi, n=5):
    step = (hi - lo) / n
    return [lo + i * step for i in range(n + 1)]


class Panel:
    """One plotting area inside a figure. Coordinates in pixels of the whole SVG."""

    def __init__(self, x0, y0, w, h, ylim=(0, 1), ylabel="", title="", xlabel="", pct=False, yfmt=None, xlog=None):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.ylim, self.ylabel, self.title, self.xlabel, self.pct, self.yfmt, self.xlog = ylim, ylabel, title, xlabel, pct, yfmt, xlog
        self.items = []

    def Y(self, v):
        lo, hi = self.ylim
        return self.y0 + self.h * (1 - (v - lo) / (hi - lo))

    def X(self, v):  # numeric x (log) for scatter
        lo, hi = self.xlog
        return self.x0 + self.w * (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))

    def frame(self, yt=None, nt=5):
        o = []
        lo, hi = self.ylim
        for t in (yt or ticks(lo, hi, nt)):
            yy = self.Y(t)
            lab = self.yfmt(t) if self.yfmt else (f"{100*t:.0f}%" if self.pct else (f"{t:.1f}" if hi <= 1.0001 else f"{t:.0f}"))
            o.append(f'<line x1="{self.x0}" x2="{self.x0+self.w}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e6e6e6"/>')
            o.append(f'<text x="{self.x0-8}" y="{yy+5:.1f}" text-anchor="end" font-size="15">{lab}</text>')
        o.append(f'<line x1="{self.x0}" x2="{self.x0}" y1="{self.y0}" y2="{self.y0+self.h}" stroke="#333"/>')
        o.append(f'<line x1="{self.x0}" x2="{self.x0+self.w}" y1="{self.y0+self.h}" y2="{self.y0+self.h}" stroke="#333"/>')
        cy = self.y0 + self.h / 2
        if self.ylabel:
            o.append(f'<text x="{self.x0-62}" y="{cy}" text-anchor="middle" font-size="16" transform="rotate(-90 {self.x0-62} {cy})">{escape(self.ylabel)}</text>')
        if self.title:
            o.append(f'<text x="{self.x0+self.w/2}" y="{self.y0-getattr(self, "tgap", 14)}" text-anchor="middle" font-size="18" font-weight="bold">{escape(self.title)}</text>')
        if self.xlabel:
            o.append(f'<text x="{self.x0+self.w/2}" y="{self.y0+self.h+62}" text-anchor="middle" font-size="16">{escape(self.xlabel)}</text>')
        return o

    def bars(self, groups, series, colours, ci=None, labels=True, fmt=None, ref=None, sub=None):
        """series: {name: [values per group]}; ci: {name: [(lo,hi) or None]}; sub: list of text under each group."""
        o = []
        if ref is not None:
            o.append(f'<line x1="{self.x0}" x2="{self.x0+self.w}" y1="{self.Y(ref):.1f}" y2="{self.Y(ref):.1f}" stroke="#777" stroke-dasharray="6 4"/>')
        slot = self.w / len(groups)
        n = len(series)
        bw = slot * 0.78 / n
        for si, (name, vals) in enumerate(series.items()):
            for gi, v in enumerate(vals):
                if v is None:
                    continue
                x = self.x0 + gi * slot + slot * 0.11 + si * bw
                top, base = self.Y(v), self.Y(max(self.ylim[0], 0))
                o.append(f'<rect x="{x:.1f}" y="{min(top,base):.1f}" width="{bw*0.92:.1f}" height="{abs(base-top):.1f}" fill="{colours[si]}"/>')
                hi_y = top
                if ci and ci.get(name) and ci[name][gi]:
                    lo_, hi_ = ci[name][gi]
                    xm = x + bw * 0.46
                    o.append(f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{self.Y(lo_):.1f}" y2="{self.Y(hi_):.1f}" stroke="black" stroke-width="1.5"/>')
                    for e in (lo_, hi_):
                        o.append(f'<line x1="{xm-5:.1f}" x2="{xm+5:.1f}" y1="{self.Y(e):.1f}" y2="{self.Y(e):.1f}" stroke="black" stroke-width="1.5"/>')
                    hi_y = self.Y(hi_)
                if labels:
                    t = fmt(v) if fmt else (f"{100*v:.0f}%" if self.pct else f"{v:.2f}")
                    o.append(f'<text x="{x+bw*0.46:.1f}" y="{hi_y-6:.1f}" text-anchor="middle" font-size="13">{t}</text>')
        for gi, g in enumerate(groups):
            cx = self.x0 + gi * slot + slot / 2
            o.append(f'<text x="{cx:.1f}" y="{self.y0+self.h+22}" text-anchor="middle" font-size="15" font-weight="bold">{escape(g)}</text>')
            if sub:
                o.append(f'<text x="{cx:.1f}" y="{self.y0+self.h+42}" text-anchor="middle" font-size="13" fill="#444">{escape(sub[gi])}</text>')
        return o

    def stacked(self, groups, layers, colours, totals=None, sub=None, labels=True, bw_frac=0.62, outline=None):
        """layers: list of (name, [values per group]); stacked from bottom. outline: list of total heights drawn as dashed box."""
        o = []
        slot = self.w / len(groups)
        bw = slot * bw_frac
        for gi in range(len(groups)):
            x = self.x0 + gi * slot + (slot - bw) / 2
            acc = 0
            if outline:
                o.append(f'<rect x="{x:.1f}" y="{self.Y(outline[gi]):.1f}" width="{bw:.1f}" height="{self.Y(0)-self.Y(outline[gi]):.1f}" fill="none" stroke="#777" stroke-dasharray="5 3"/>')
            for li, (name, vals) in enumerate(layers):
                v = vals[gi]
                if v <= 0:
                    continue
                y1, y2 = self.Y(acc + v), self.Y(acc)
                o.append(f'<rect x="{x:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{y2-y1:.1f}" fill="{colours[li]}" stroke="white" stroke-width="0.8"/>')
                if labels and (y2 - y1) > 16:
                    t = f"{100*v:.0f}%" if self.pct else f"{v:g}"
                    o.append(f'<text x="{x+bw/2:.1f}" y="{(y1+y2)/2+5:.1f}" text-anchor="middle" font-size="13">{t}</text>')
                acc += v
            if totals:
                top = max(acc, outline[gi] if outline else acc)
                o.append(f'<text x="{x+bw/2:.1f}" y="{self.Y(top)-7:.1f}" text-anchor="middle" font-size="14" font-weight="bold">{escape(totals[gi])}</text>')
            cx = self.x0 + gi * slot + slot / 2
            o.append(f'<text x="{cx:.1f}" y="{self.y0+self.h+22}" text-anchor="middle" font-size="15" font-weight="bold">{escape(groups[gi])}</text>')
            if sub:
                o.append(f'<text x="{cx:.1f}" y="{self.y0+self.h+42}" text-anchor="middle" font-size="13" fill="#444">{escape(sub[gi])}</text>')
        return o


def legend(x, y, items, horizontal=True, gap=None):
    o, cx = [], x
    for i, (label, colour, kind) in enumerate(items):
        yy = y if horizontal else y + 24 * i
        xx = cx if horizontal else x
        if kind == "line":
            o.append(f'<line x1="{xx}" x2="{xx+22}" y1="{yy-5}" y2="{yy-5}" stroke="{colour}" stroke-width="2" stroke-dasharray="6 4"/>')
        elif kind == "dot":
            o.append(f'<circle cx="{xx+8}" cy="{yy-5}" r="7" fill="{colour}"/>')
        elif kind == "split":
            o.append(f'<rect x="{xx}" y="{yy-14}" width="9" height="18" fill="{colour[0]}"/><rect x="{xx+9}" y="{yy-14}" width="9" height="18" fill="{colour[1]}"/>')
        elif kind == "ci":
            o.append(f'<line x1="{xx+8}" x2="{xx+8}" y1="{yy-13}" y2="{yy+3}" stroke="black" stroke-width="1.5"/><line x1="{xx+3}" x2="{xx+13}" y1="{yy-13}" y2="{yy-13}" stroke="black"/><line x1="{xx+3}" x2="{xx+13}" y1="{yy+3}" y2="{yy+3}" stroke="black"/>')
        else:
            o.append(f'<rect x="{xx}" y="{yy-14}" width="18" height="18" fill="{colour}" stroke="#888" stroke-width="0.5"/>')
        o.append(f'<text x="{xx+28}" y="{yy}" font-size="15">{escape(label)}</text>')
        cx += gap or (40 + 9 * len(label))
    return o


def svg(width, height, parts, title=None):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" {FONT}>',
         f'<rect width="{width}" height="{height}" fill="white"/>']
    if title:
        o.append(f'<text x="{width/2}" y="30" text-anchor="middle" font-size="20" font-weight="bold">{escape(title)}</text>')
    return "\n".join(o + parts + ["</svg>"])

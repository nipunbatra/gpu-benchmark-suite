"""Aggregate per-host benchmark results into a comparison table + SVG chart.

Reads results/*.yaml (one per server, produced by run.sh) and emits:
  - a console table
  - assets/benchmarks.svg   (roomy horizontal bar chart, per-metric; no deps)
  - assets/benchmarks.html  (raw-number table, ready to paste into the Quarto page)

No third-party dependencies beyond PyYAML, so it runs anywhere (laptop included).
"""
import os
import glob
import html
import yaml

RESULTS = "results"
ASSETS = "assets"

# (display label, yaml section, metric key, higher-is-better)
# Grouped: raw compute, then training, then inference, then storage — so a viewer can see
# *why* numbers differ (e.g. a big GPU dominates compute/training even if small-batch
# inference looks flat).
METRICS = [
    ("Raw compute (TFLOPS fp16)", "Compute", "Matmul_FP16_TFLOPS", True),
    ("Training: ResNet50 (img/s)", "Training", "Images_per_Sec", True),
    ("Inference: ResNet50 (img/s)", "Classification", "Images_per_Sec", True),
    ("Inference: detection (FPS)", "Detection", "Steady_FPS", True),
    ("Inference: LLM (tok/s)", "LLM", "Steady_Tokens_per_Sec", True),
    ("Data loading (img/s)", "Storage", "DataLoader_Images_per_Sec", True),
]

# Most to least powerful: measured FP16 compute summed over each machine's GPUs.
HOST_ORDER = ["ramanujan", "kalpana", "bhaskar", "sustain", "mani", "vikram", "aryabhata"]

# Okabe-Ito-derived palette. Direct row labels and selection outlines mean the chart
# never relies on colour alone, but these hues also remain distinguishable for most
# viewers with colour-vision deficiencies.
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#3D3D3D"]
# Each machine keeps its colour whatever the order; unknown hosts take the palette in turn.
HOST_COLORS = {"ramanujan": "#0072B2", "bhaskar": "#E69F00", "sustain": "#009E73",
               "aryabhata": "#CC79A7", "vikram": "#56B4E9", "mani": "#D55E00",
               "kalpana": "#3D3D3D"}


def host_color(host, index):
    return HOST_COLORS.get(host.lower(), COLORS[index % len(COLORS)])


def load_hosts():
    hosts = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "*.yaml"))):
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        name = data.get("Meta", {}).get("host") or os.path.splitext(os.path.basename(path))[0]
        hosts[name] = data
    return hosts


def metric_value(data, section, key):
    return (data.get(section) or {}).get(key)


def ordered_cols(hosts):
    priority = {host: index for index, host in enumerate(HOST_ORDER)}
    return sorted(hosts, key=lambda host: (priority.get(host.lower(), len(priority)), host.lower()))


def display_host(host):
    return host.replace("_", " ").replace("-", " ").title()


def short_gpu(data):
    return (str(data.get("Meta", {}).get("gpu", ""))
            .replace("NVIDIA ", "")
            .replace("-SXM4-80GB", "")
            .replace(" Workstation Edition", ""))


def attr(value):
    return html.escape(str(value), quote=True)


def console_table(hosts):
    cols = ordered_cols(hosts)
    width = max([len(m[0]) for m in METRICS] + [12])
    header = "Metric".ljust(width) + "".join(h.rjust(16) for h in cols)
    print(header)
    print("-" * len(header))
    for label, section, key, _ in METRICS:
        row = label.ljust(width)
        for h in cols:
            v = metric_value(hosts[h], section, key)
            row += (f"{v:.1f}" if isinstance(v, (int, float)) else "-").rjust(16)
        print(row)
    print()
    for h in cols:
        m = hosts[h].get("Meta", {})
        print(f"  {h}: {m.get('gpu','?')} x{m.get('gpu_count','?')}  ({m.get('vram_gb_each','?')} GB each)")


def html_table(hosts):
    cols = ordered_cols(hosts)
    out = ['<table>', '  <tr><th>Benchmark</th>' + "".join(f'<th>{html.escape(h)}</th>' for h in cols) + '</tr>']
    out.append('  <tr><td><b>GPU</b></td>' + "".join(
        f'<td>{html.escape(str(hosts[h].get("Meta",{}).get("gpu","-")))}</td>' for h in cols) + '</tr>')
    for label, section, key, _ in METRICS:
        cells = ""
        for h in cols:
            v = metric_value(hosts[h], section, key)
            cells += f'<td>{v:.1f}</td>' if isinstance(v, (int, float)) else '<td>-</td>'
        out.append(f'  <tr><td>{html.escape(label)}</td>{cells}</tr>')
    out.append('</table>')
    return "\n".join(out)


def _fmt(v):
    return f"{v:.1f}"


def svg_chart(hosts):
    """Accessible interactive horizontal bar chart.

    Bars are normalised independently within each metric and retain their raw-value
    labels. Every row names its machine, while hover/focus/tap and the machine chips
    expose exact details and let a viewer trace one system across all metrics.
    """
    cols = ordered_cols(hosts)
    groups = [(label, [metric_value(hosts[h], section, key) for h in cols])
              for label, section, key, _ in METRICS]

    n = len(cols)
    W = 960
    EDGE, LM, RM = 24, 205, 76
    bar_h, row_step, heading_h, grp_gap = 16, 24, 26, 18
    grp_h = heading_h + n * row_step
    plot_w = W - LM - RM

    chip_specs = [("all", "", "All machines")]
    for i, host in enumerate(cols):
        chip_specs.append((str(i), host, f"{display_host(host)} · {short_gpu(hosts[host])}"))

    chip_positions = []
    chip_x, chip_y = EDGE, 66
    for series, host, label in chip_specs:
        chip_w = max(78, 34 + int(len(label) * 6.7))
        if chip_x + chip_w > W - EDGE:
            chip_x = EDGE
            chip_y += 38
        chip_positions.append((series, host, label, chip_x, chip_y, chip_w))
        chip_x += chip_w + 8

    chip_bottom = max(y + 30 for _, _, _, _, y, _ in chip_positions)
    detail_y = chip_bottom + 12
    groups_y = detail_y + 66
    content_h = len(groups) * (grp_h + grp_gap) - grp_gap
    H = groups_y + content_h + 28

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
         f'font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" '
         f'role="group" aria-labelledby="chart-title chart-desc">']
    s.append('<title id="chart-title">Interactive GPU benchmark comparison</title>')
    s.append('<desc id="chart-desc">Six benchmark metrics across six Sustainability Lab machines. '
             'Bars are scaled independently within each metric. Every row includes its machine name '
             'and measured value; hover, focus, or select a row for details.</desc>')
    s.append('''<style><![CDATA[
      .machine-control { cursor: pointer; }
      .bar, .hit-target, .host-label, .value-label, .chip-bg, .chip-label {
        transition: opacity 180ms ease, fill 180ms ease, stroke 180ms ease;
      }
      .data-point .hit-target { fill: transparent; }
      .data-point:hover .hit-target,
      .data-point:focus .hit-target,
      .data-point.is-active .hit-target { fill: #eef2f7; }
      .data-point:focus { outline: none; }
      .data-point:focus .hit-target { stroke: #1f2937; stroke-width: 2; }
      .data-point.is-active .bar { stroke: #1f2937; stroke-width: 2; }
      .data-point.is-active .host-label { fill: #111827; font-weight: 700; }
      .data-point.is-dimmed .bar { opacity: .16; }
      .data-point.is-dimmed .host-label,
      .data-point.is-dimmed .value-label { opacity: .48; }
      .machine-chip:focus { outline: none; }
      .machine-chip:focus .chip-bg { stroke: #1f2937; stroke-width: 2; }
      .machine-chip:hover .chip-bg { fill: #f3f4f6; }
      .machine-chip.is-active .chip-bg { fill: #1f2937; stroke: #1f2937; }
      .machine-chip.is-active .chip-label { fill: white; font-weight: 700; }
      .machine-chip.is-active .chip-swatch { stroke: white; stroke-width: 2; }
      @media (prefers-reduced-motion: reduce) {
        .bar, .hit-target, .host-label, .value-label, .chip-bg, .chip-label {
          transition: none;
        }
      }
    ]]></style>''')
    s.append(f'<rect class="chart-background" width="{W}" height="{H}" fill="white"/>')
    s.append('<text x="24" y="28" font-size="20" font-weight="700" fill="#1f2937">'
             'ML benchmark comparison</text>')
    s.append('<text x="24" y="49" font-size="12.5" fill="#4b5563">'
             'Bars are scaled separately within each metric. Select a machine to trace it across all rows.</text>')

    for series, host, label, x, y, width in chip_positions:
        is_all = series == "all"
        heading = "All machines" if is_all else f"{display_host(host)} · {short_gpu(hosts[host])}"
        detail = ("Showing every machine." if is_all else
                  "Selected across all six metrics. Choose a row for its exact value and rank.")
        active = " is-active" if is_all else ""
        pressed = "true" if is_all else "false"
        aria = "Show all machines" if is_all else f"Select {heading} across all metrics"
        s.append(f'<g class="machine-control machine-chip{active}" data-series="{series}" '
                 f'data-host="{attr(host)}" data-heading="{attr(heading)}" '
                 f'data-detail="{attr(detail)}" tabindex="0" role="button" '
                 f'aria-pressed="{pressed}" aria-label="{attr(aria)}">')
        s.append(f'<title>{html.escape(aria)}</title>')
        s.append(f'<rect class="chip-bg" x="{x}" y="{y}" width="{width}" height="30" rx="15" '
                 f'fill="white" stroke="#cbd5e1"/>')
        text_x = x + 14
        if not is_all:
            colour = host_color(host, int(series))
            s.append(f'<circle class="chip-swatch" cx="{x+16}" cy="{y+15}" r="5" fill="{colour}"/>')
            text_x = x + 28
        s.append(f'<text class="chip-label" x="{text_x}" y="{y+20}" font-size="12" '
                 f'fill="#374151">{html.escape(label)}</text>')
        s.append('</g>')

    s.append(f'<g id="details-panel" role="status" aria-live="polite">')
    s.append(f'<rect x="{EDGE}" y="{detail_y}" width="{W - 2*EDGE}" height="52" rx="8" '
             f'fill="#f8fafc" stroke="#dbe3ec"/>')
    s.append(f'<text id="details-heading" x="{EDGE+16}" y="{detail_y+22}" font-size="13" '
             f'font-weight="700" fill="#1f2937">Explore the results</text>')
    s.append(f'<text id="details-copy" x="{EDGE+16}" y="{detail_y+41}" font-size="12" '
             f'fill="#4b5563">Hover, focus, or tap a row. Select a machine above to keep its results highlighted.</text>')
    s.append('</g>')

    y = groups_y
    for gi, (label, vals) in enumerate(groups):
        nums = [v for v in vals if isinstance(v, (int, float)) and v > 0]
        mx = max(nums) if nums else 1.0
        if gi % 2 == 0:
            s.append(f'<rect x="0" y="{y-6}" width="{W}" height="{grp_h+12}" fill="#fafbfc"/>')
        s.append(f'<text x="{EDGE}" y="{y+17}" font-size="13.5" font-weight="700" '
                 f'fill="#273444">{html.escape(label)}</text>')
        s.append(f'<line x1="{LM}" y1="{y+heading_h-4}" x2="{LM}" '
                 f'y2="{y+grp_h-5}" stroke="#d7dde5"/>')
        for i, h in enumerate(cols):
            v = vals[i]
            by = y + heading_h + i * row_step
            c = host_color(h, i)
            host_label = display_host(h)
            gpu_label = short_gpu(hosts[h])
            heading = f"{host_label} · {gpu_label}"
            if isinstance(v, (int, float)) and v > 0:
                bw = max(3, v / mx * plot_w)
                rank = 1 + sum(other > v for other in nums)
                detail = f"{label}: {_fmt(v)} · rank {rank} of {len(nums)}"
                aria = f"{heading}. {label}: {_fmt(v)}. Rank {rank} of {len(nums)}."
            else:
                bw = None
                detail = f"{label}: not measured"
                aria = f"{heading}. {label}: not measured."

            s.append(f'<g class="machine-control data-point" data-series="{i}" '
                     f'data-host="{attr(h)}" data-heading="{attr(heading)}" '
                     f'data-detail="{attr(detail)}" tabindex="0" role="button" '
                     f'aria-pressed="false" aria-label="{attr(aria)}">')
            s.append(f'<title>{html.escape(aria)}</title>')
            s.append(f'<rect class="hit-target" x="{EDGE}" y="{by-4}" '
                     f'width="{W - 2*EDGE}" height="{row_step}" rx="4"/>')
            s.append(f'<text class="host-label" x="{LM-12}" y="{by+bar_h-3}" '
                     f'text-anchor="end" font-size="12" fill="#4b5563">{html.escape(host_label)}</text>')
            if bw is not None:
                s.append(f'<rect class="bar" x="{LM}" y="{by}" width="{bw:.1f}" '
                         f'height="{bar_h}" fill="{c}" rx="2"/>')
                s.append(f'<text class="value-label" x="{LM+bw+7:.1f}" y="{by+bar_h-3}" '
                         f'font-size="12" fill="#374151">{_fmt(v)}</text>')
            else:
                s.append(f'<text class="value-label" x="{LM+6}" y="{by+bar_h-3}" '
                         f'font-size="11" fill="#9ca3af">not measured</text>')
            s.append('</g>')
        y += grp_h + grp_gap

    s.append('''<script><![CDATA[
      (() => {
        const controls = Array.from(document.querySelectorAll('.machine-control'));
        const points = Array.from(document.querySelectorAll('.data-point'));
        const chips = Array.from(document.querySelectorAll('.machine-chip'));
        const heading = document.getElementById('details-heading');
        const copy = document.getElementById('details-copy');
        let pinnedControl = null;

        const defaultHeading = 'Explore the results';
        const defaultCopy = 'Hover, focus, or tap a row. Select a machine above to keep its results highlighted.';

        function setHash(host) {
          try {
            const next = host ? `#${encodeURIComponent(host)}` : `${location.pathname}${location.search}`;
            history.replaceState(null, '', next);
          } catch (_) {
            // The static chart still works if its embedding context blocks history access.
          }
        }

        function render(control, isPinned = false) {
          const series = control && control.dataset.series !== 'all'
            ? control.dataset.series
            : null;

          points.forEach((point) => {
            const active = series !== null && point.dataset.series === series;
            point.classList.toggle('is-active', active);
            point.classList.toggle('is-dimmed', series !== null && !active);
            point.setAttribute('aria-pressed', String(isPinned && active));
          });

          chips.forEach((chip) => {
            const active = series === null
              ? chip.dataset.series === 'all'
              : chip.dataset.series === series;
            chip.classList.toggle('is-active', active);
            chip.setAttribute('aria-pressed', String(isPinned ? active : series === null && active));
          });

          heading.textContent = control ? control.dataset.heading : defaultHeading;
          copy.textContent = control ? control.dataset.detail : defaultCopy;
        }

        function restorePinned() {
          render(pinnedControl, Boolean(pinnedControl));
        }

        function clearSelection(updateLocation = true) {
          pinnedControl = null;
          render(null, false);
          if (updateLocation) setHash('');
        }

        function toggle(control) {
          if (control.dataset.series === 'all' || pinnedControl === control) {
            clearSelection();
            return;
          }
          pinnedControl = control;
          render(control, true);
          setHash(control.dataset.host || '');
        }

        controls.forEach((control) => {
          control.addEventListener('pointerenter', () => render(control, false));
          control.addEventListener('pointerleave', restorePinned);
          control.addEventListener('focus', () => render(control, false));
          control.addEventListener('blur', restorePinned);
          control.addEventListener('click', () => toggle(control));
          control.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault();
              toggle(control);
            } else if (event.key === 'Escape') {
              event.preventDefault();
              clearSelection();
            }
          });
        });

        const initialHost = decodeURIComponent(location.hash.slice(1));
        const initialChip = initialHost
          ? chips.find((chip) => chip.dataset.host === initialHost)
          : null;
        if (initialChip) {
          pinnedControl = initialChip;
          render(initialChip, true);
        } else {
          render(null, false);
        }
      })();
    ]]></script>''')
    s.append('</svg>')
    return "\n".join(s)


def main():
    hosts = load_hosts()
    if not hosts:
        print(f"No results found in {RESULTS}/*.yaml — run ./run.sh on each server and copy them here.")
        return
    console_table(hosts)
    os.makedirs(ASSETS, exist_ok=True)
    with open(os.path.join(ASSETS, "benchmarks.svg"), "w") as f:
        f.write(svg_chart(hosts))
    with open(os.path.join(ASSETS, "benchmarks.html"), "w") as f:
        f.write(html_table(hosts))
    print(f"\nWrote {ASSETS}/benchmarks.svg and {ASSETS}/benchmarks.html")


if __name__ == "__main__":
    main()

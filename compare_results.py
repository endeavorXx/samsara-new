#!/usr/bin/env python3
"""
compare_results.py - Compare streaming pipeline results across optimization types.

Usage:
    python compare_results.py <results_dir1> [results_dir2] ...

Example:
    python compare_results.py results/azure/2026_05_25_11_06_15/ results/azure/2026_05_25_12_00_00/
"""
import json, os, sys, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OPT_SUFFIXES = [
    'aider_iter3_cand9', 'aider_iter3', 'aider_iter2',
    'physical', 'logical', 'semantic', 'naive',
]

COLORS = {
    'naive': '#FF6B6B', 'semantic': '#4ECDC4', 'logical': '#45B7D1',
    'physical': '#96CEB4', 'aider_iter2': '#FFEAA7',
    'aider_iter3': '#DDA0DD', 'aider_iter3_cand9': '#FFB347', 'unknown': '#C0C0C0',
}
MARKERS = {
    'naive': 'o', 'semantic': 's', 'logical': 'D', 'physical': '^',
    'aider_iter2': '*', 'aider_iter3': 'P', 'aider_iter3_cand9': 'X', 'unknown': 'v',
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_base_and_opt(query_name):
    for sfx in OPT_SUFFIXES:
        if query_name.endswith('_' + sfx):
            return query_name[:-(len(sfx) + 1)], sfx
    return query_name, 'unknown'


def analyze_file(file_path):
    """Parse a single result .txt and return metrics dict."""
    lines = []
    with open(file_path, 'r') as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                lines.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    if not lines:
        return None

    sample = lines[0]
    has_car_presence = 'Car Presence' in sample
    has_result_dict = isinstance(sample.get('Result'), dict)
    has_gt_dict = isinstance(sample.get('Ground Truth'), dict)
    has_gt_int = isinstance(sample.get('Ground Truth'), (int, float))
    has_result_list = isinstance(sample.get('Result'), list)
    has_gt_list = isinstance(sample.get('Ground Truth'), list)
    is_windowed = 'Processed Frames' in sample

    total, llm_called, skipped, errors = 0, 0, 0, 0
    frame_lats, llm_lats = [], []
    correct, evaluated = 0, 0

    for d in lines:
        total += 1
        fl = d.get('Frame Latency', 0)
        ll = d.get('LLM Latency', 0)
        frame_lats.append(fl)
        if d.get('Error', False):
            errors += 1

        llm_val = d.get('LLM', '')
        car_p = d.get('Car Presence', '')

        # Determine LLM call vs skip
        if has_car_presence:
            if car_p in ('SKIPPED', 'NO') or llm_val == 'NO CALL':
                skipped += 1
            else:
                llm_called += 1
                llm_lats.append(ll)
        elif is_windowed:
            llm_called += 1
            llm_lats.append(ll)
            skipped += d.get('Skipped Frames', 0)
        else:
            if llm_val == 'NO CALL':
                skipped += 1
            else:
                llm_called += 1
                llm_lats.append(ll)

        # --- Accuracy ---
        result = d.get('Result')
        gt = d.get('Ground Truth')

        if car_p == 'SKIPPED':
            continue

        if has_gt_int:
            # Volleyball style
            evaluated += 1
            if isinstance(result, str) and result not in ('SKIP', 'SKIPPED', ''):
                if has_gt_dict is False and isinstance(gt, (int, float)):
                    pred = 1 if result.strip().lower() in ('left', 'right') else 0
                    if pred == int(gt):
                        correct += 1
            elif isinstance(result, (int, float)):
                if int(result) == int(gt):
                    correct += 1
        elif is_windowed and isinstance(result, str) and isinstance(gt, str):
            evaluated += 1
            if result.strip().lower() == gt.strip().lower():
                correct += 1
        elif has_result_list and has_gt_list:
            evaluated += 1
            pred_actions = [str(item[0]).lower().strip() for item in result if isinstance(item, (list, tuple)) and len(item) > 0]
            gt_actions = [str(item[0]).lower().strip() for item in gt if isinstance(item, (list, tuple)) and len(item) > 0]
            
            acc = sum([1/3 if r in gt_actions else 0 for r in pred_actions])
            correct += acc
        elif has_result_dict and has_gt_dict:
            if car_p not in ('NO', ''):
                evaluated += 1
                matches, fields = 0, 0
                for key in ('plate', 'brand', 'color'):
                    gv = str(gt.get(key, '')).upper().strip()
                    if gv:
                        fields += 1
                        rv = str(result.get(key, '')).upper().strip()
                        if rv and rv not in ('PLATE', 'BRAND', 'COLOR', 'FILTER', 'OTHER', '') and rv == gv:
                            matches += 1
                if fields > 0 and matches == fields:
                    correct += 1

    if total == 0:
        return None

    total_fl = sum(frame_lats)
    acc = correct / evaluated if evaluated > 0 else None

    return {
        'total_frames': total,
        'llm_calls': llm_called,
        'skipped_frames': skipped,
        'error_frames': errors,
        'llm_call_rate': round(llm_called / total, 4),
        'avg_frame_latency_ms': round((total_fl / total) * 1000, 2),
        'avg_llm_latency_s': round(float(np.mean(llm_lats)), 4) if llm_lats else 0,
        'median_llm_latency_s': round(float(np.median(llm_lats)), 4) if llm_lats else 0,
        'p95_frame_latency_ms': round(float(np.percentile(frame_lats, 95)) * 1000, 2),
        'p99_frame_latency_ms': round(float(np.percentile(frame_lats, 99)) * 1000, 2),
        'throughput_fps': round(total / total_fl, 2) if total_fl > 0 else 0,
        'llm_throughput_fps': round(llm_called / sum(llm_lats), 2) if llm_lats and sum(llm_lats) > 0 else 0,
        'accuracy': round(acc, 4) if acc is not None else None,
        'evaluated_frames': evaluated,
    }


def discover_results(results_dirs):
    """Walk directories and map task -> base_query -> opt_type -> filepath."""
    tree = defaultdict(lambda: defaultdict(dict))
    for rd in results_dirs:
        rd = Path(rd)
        if not rd.exists():
            print(f"  Warning: {rd} not found, skipping.")
            continue
        for txt in rd.rglob('*.txt'):
            base_q, opt = extract_base_and_opt(txt.stem)
            parts = txt.relative_to(rd).parts
            topic = parts[0] if parts else 'unknown'
            task = topic.replace('_aider', '')
            tree[task][base_q][opt] = str(txt)
    return tree


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_bars(all_metrics, output_dir):
    """Bar charts comparing metrics across optimization types per query."""
    metrics_cfg = [
        ('throughput_fps', 'Throughput (FPS)', True),
        ('avg_frame_latency_ms', 'Avg Frame Lat (ms)', False),
        ('avg_llm_latency_s', 'Avg LLM Lat (s)', False),
        ('llm_call_rate', 'LLM Call Rate', False),
        ('accuracy', 'Accuracy', True),
    ]
    for task, queries in all_metrics.items():
        for bq, opts in queries.items():
            n = len(metrics_cfg)
            fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 5))
            if n == 1:
                axes = [axes]
            fig.suptitle(f'{task} / {bq}', fontsize=14, fontweight='bold', y=1.02)
            opt_names = sorted(opts.keys())

            for idx, (mkey, mlabel, higher) in enumerate(metrics_cfg):
                ax = axes[idx]
                vals, labs, cols = [], [], []
                for o in opt_names:
                    v = opts[o].get(mkey)
                    if v is not None:
                        vals.append(v); labs.append(o); cols.append(COLORS.get(o, '#aaa'))
                if not vals:
                    ax.set_title(mlabel); ax.text(.5, .5, 'N/A', ha='center', va='center', transform=ax.transAxes)
                    continue
                bars = ax.bar(range(len(vals)), vals, color=cols, edgecolor='#333', lw=.8)
                ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
                ax.set_title(mlabel, fontsize=10); ax.set_ylabel(mlabel, fontsize=8)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width()/2, b.get_height(), f'{v:.3g}', ha='center', va='bottom', fontsize=7)
                best = vals.index(max(vals)) if higher else vals.index(min(vals))
                bars[best].set_edgecolor('#FF0000'); bars[best].set_linewidth(2.5)

            plt.tight_layout()
            p = os.path.join(output_dir, f'bars_{task}_{bq}.png')
            fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
            print(f'  Saved: {p}')


def plot_pareto(all_metrics, output_dir):
    """Throughput vs Accuracy scatter with Pareto frontier."""
    for task, queries in all_metrics.items():
        for bq, opts in queries.items():
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.set_title(f'Throughput vs Accuracy\n{task} / {bq}', fontsize=13, fontweight='bold')
            ax.set_xlabel('Throughput (FPS)'); ax.set_ylabel('Accuracy')
            pts = []
            for o, m in opts.items():
                tp, acc = m.get('throughput_fps'), m.get('accuracy')
                if tp is not None and acc is not None:
                    ax.scatter(tp, acc, c=COLORS.get(o, '#aaa'), marker=MARKERS.get(o, 'o'),
                               s=200, edgecolors='#333', lw=1.2, label=o, zorder=5)
                    ax.annotate(o, (tp, acc), textcoords='offset points', xytext=(8, 8), fontsize=9)
                    pts.append((tp, acc))
            if len(pts) < 2:
                plt.close(fig); continue
            ax.legend(fontsize=9, loc='lower right'); ax.grid(True, alpha=.3)
            # Pareto frontier
            pts.sort(); pareto = [pts[0]]; best_acc = pts[0][1]
            for p in pts[1:]:
                if p[1] >= best_acc:
                    pareto.append(p); best_acc = p[1]
            if len(pareto) > 1:
                ax.plot([p[0] for p in pareto], [p[1] for p in pareto], 'r--', alpha=.5, lw=2)
            p = os.path.join(output_dir, f'pareto_{task}_{bq}.png')
            fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig)
            print(f'  Saved: {p}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_results.py <results_dir1> [results_dir2] ...")
        print("Example: python compare_results.py results/azure/2026_05_25_11_06_15/")
        sys.exit(1)

    dirs = sys.argv[1:]
    output_dir = 'comparison_output'
    os.makedirs(output_dir, exist_ok=True)

    print("Discovering result files...")
    tree = discover_results(dirs)
    for task, queries in tree.items():
        for bq, opts in queries.items():
            print(f"  {task}/{bq}: {list(opts.keys())}")

    print("\nAnalyzing...")
    all_metrics = defaultdict(lambda: defaultdict(dict))
    for task, queries in tree.items():
        for bq, opts in queries.items():
            for opt, fpath in opts.items():
                m = analyze_file(fpath)
                if m:
                    all_metrics[task][bq][opt] = m
                    print(f"  ✓ {task}/{bq}/{opt}: {m['total_frames']} frames, "
                          f"LLM={m['llm_call_rate']:.1%}, throughput={m['throughput_fps']} FPS"
                          + (f", accuracy={m['accuracy']:.2%}" if m['accuracy'] is not None else ""))
                else:
                    print(f"  ✗ {task}/{bq}/{opt}: no data")

    # Save JSON
    json_path = os.path.join(output_dir, 'all_metrics.json')
    with open(json_path, 'w') as f:
        json.dump(dict({k: dict({k2: dict(v2) for k2, v2 in v.items()}) for k, v in all_metrics.items()}), f, indent=2)
    print(f"\nMetrics saved to {json_path}")

    # Plots
    print("\nGenerating bar charts...")
    plot_bars(all_metrics, output_dir)
    print("\nGenerating Pareto plots...")
    plot_pareto(all_metrics, output_dir)
    print("\nDone!")


if __name__ == '__main__':
    main()

"""Plot connected-component areas from saved full-frame probability maps."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    config = json.loads((root / 'configuration.json').read_text())
    assert config['min_area'] == 0 and config['close_px'] == 0
    out = root / 'prediction_sizes'
    out.mkdir(exist_ok=True)
    rows = []
    paths = sorted((root / 'baseline' / 'probabilities').glob('*.npy'))
    assert len(paths) == len(config['validation_files'])
    for path in paths:
        probability = np.load(path, mmap_mode='r')
        binary = (probability >= config['threshold']).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for index in range(1, count):
            rows.append(dict(file_name=path.name.removesuffix('.npy'), instance_id=index,
                             area_pixels=int(stats[index, cv2.CC_STAT_AREA]),
                             width_pixels=int(stats[index, cv2.CC_STAT_WIDTH]),
                             height_pixels=int(stats[index, cv2.CC_STAT_HEIGHT])))
    table = pd.DataFrame(rows)
    table.to_csv(out / 'predicted_instance_sizes.csv', index=False)
    areas = table.area_pixels.to_numpy()
    summary = dict(model='Original unpruned checkpoint', images=len(paths),
                   predicted_instances=len(areas), threshold=config['threshold'], connectivity=8,
                   minimum_area_filter=0, min_pixels=int(areas.min()), max_pixels=int(areas.max()),
                   mean_pixels=float(areas.mean()), median_pixels=float(np.median(areas)),
                   percentiles={str(q):float(np.percentile(areas,q)) for q in (10,25,50,75,90,95,99)},
                   instances_below_25_pixels=int((areas < 25).sum()),
                   fraction_below_25_pixels=float((areas < 25).mean()),
                   total_foreground_pixels=int(areas.sum()))
    (out / 'size_summary.json').write_text(json.dumps(summary, indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(11, 6.2), facecolor='#f8fafc')
    ax.set_facecolor('#f8fafc')
    bins = np.geomspace(.85, max(areas.max()*1.12, 2), 46)
    ax.hist(areas, bins=bins, color='#287fa5', edgecolor='#f8fafc', linewidth=.6)
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}' if v>=1 else ''))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.axvline(np.median(areas), color='#d66b23', linestyle='--', linewidth=2,
               label=f'Median: {np.median(areas):,.0f} pixels')
    ax.set(xlabel='Predicted instance area (foreground pixels; logarithmic scale)',
           ylabel='Number of predicted instances', xlim=(.85, bins[-1]))
    ax.grid(axis='y', color='#dbe3ea', alpha=.75)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='upper left')
    fig.suptitle('How large are the model\'s predicted filaments?', x=.09, y=.96,
                 ha='left', fontsize=19, fontweight='bold', color='#16324f')
    fig.text(.09, .893, f'{len(areas):,} predicted instances across {len(paths)} full validation images · Original model',
             color='#516478', fontsize=11)
    text = (f'Middle 50%: {np.percentile(areas,25):,.0f}–{np.percentile(areas,75):,.0f} pixels\n'
            f'Range: {areas.min():,}–{areas.max():,} pixels\n'
            f'Below 25 pixels: {(areas<25).mean():.1%} of instances')
    ax.text(.98,.94,text,transform=ax.transAxes,ha='right',va='top',linespacing=1.7,
            bbox=dict(boxstyle='round,pad=.8',facecolor='white',edgecolor='#dbe3ea'))
    fig.text(.09,.025,'Size = foreground-pixel count per 8-connected component. Threshold 0.5; no minimum-size filter.\n'
             'Each prediction is counted once per image, regardless of the number of ground-truth annotators.',
             fontsize=9,color='#516478')
    fig.subplots_adjust(left=.09,right=.98,bottom=.18,top=.83)
    fig.savefig(out / 'predicted_instance_area_distribution.png', dpi=180)
    fig.savefig(out / 'predicted_instance_area_distribution.svg')
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

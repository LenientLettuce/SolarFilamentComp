"""Render 15 medium and 15 worst frozen-model validation walkthroughs."""
import csv
import hashlib
import html
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(RUN.parents[1]))

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from MOAB.memory import limit_working_set
from MOAB.storage import read_json, write_json
from MOAB.routing import DrawingTargets
from MOAB.routing_backend import load_router, sha256
from MOAB.segmenters import load_models
from MOAB.filament_candidates import predict_members, build_candidates
from MOAB.filament_ranker import FilamentRanker, RankedFrame
from MOAB.ensemble import truth_for
from MOAB import validation_report as reporting
from pipeline import data
from pipeline.evaluate import score


def gallery(selection):
    content = ['<!doctype html><html lang="en"><meta charset="utf-8">',
               '<meta name="viewport" content="width=device-width,initial-scale=1">',
               '<title>ANAlysis: 15 medium and 15 worst</title><style>',
               'body{background:#111827;color:#e5e7eb;font:17px system-ui;max-width:1500px;margin:auto;padding:24px}',
               'a{color:#67e8f9}img{width:100%;border-radius:10px}article{margin:36px 0}p{line-height:1.6}',
               'table{border-collapse:collapse}td,th{padding:8px 16px;border-bottom:1px solid #374151;text-align:right}',
               '</style><h1>ANAlysis: 15 medium and 15 worst walkthroughs</h1>',
               f'<p>Balanced ridge detector + native router + frozen Nightmare Spell 50/50 experts. '
               f'Mean PQ across all 106 frames: <b>{selection["mean_image_pq"]:.6f}</b>. '
               'Medium = closest to mean image PQ; worst = lowest image PQ. '
               'Groups contain 30 distinct files. Each output was freshly inferred and checked against the full report.</p>',
               '<p><a href="#medium">15 medium</a> · <a href="#worst">15 worst</a> · '
               '<a href="selected_scores.csv">Selected scores</a> · <a href="../report/gallery.html">Full-run gallery</a></p>']
    for group in ('medium', 'worst'):
        rows = [r for r in selection['images'] if r['group'] == group]
        content += [f'<h2 id="{group}">{group.title()} — 15 examples</h2>',
                    f'<p><a href="{group}/overview.png">Open group overview</a></p>',
                    f'<a href="{group}/overview.png"><img loading="lazy" src="{group}/overview.png" alt="{group} overview"></a>']
        for i, row in enumerate(rows, 1):
            prefix = f'{group}/{group}_{Path(row["filename"]).stem}'
            content += [f'<article><h3>{i:02d}. {html.escape(row["filename"])} — PQ {row["pq"]:.6f}</h3>',
                        f'<p>TP / FP / FN: {row["tp"]} / {row["fp"]} / {row["fn"]}. '
                        f'<a href="{prefix}_walkthrough.png">Full walkthrough</a> · '
                        f'<a href="{prefix}_final.png">Native-resolution final overlay</a></p>',
                        f'<a href="{prefix}_walkthrough.png"><img loading="lazy" src="{prefix}_walkthrough.png" '
                        f'alt="{group} inference walkthrough {i}"></a></article>']
    content.append('</html>')
    (HERE / 'gallery.html').write_text('\n'.join(content), encoding='utf8')


def overview(rows, group):
    width, height = 350, 400
    sheet = Image.new('RGB', (5*width, 3*height+60), '#111827')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
    title = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 24)
    draw.text((15, 15), f'ANAlysis — {group.title()} 15 — balanced ridge + native router', font=title, fill='white')
    for i, row in enumerate(rows):
        x, y = (i%5)*width+8, (i//5)*height+65
        path = HERE / group / f'{group}_{Path(row["filename"]).stem}_final.png'
        with Image.open(path) as picture:
            sheet.paste(picture.resize((334, 334)), (x, y))
        draw.text((x, y+337), f'{i+1:02d}. PQ {row["pq"]:.4f} · TP/FP/FN {row["tp"]}/{row["fp"]}/{row["fn"]}', font=font, fill='white')
        draw.text((x, y+360), row['filename'], font=font, fill='#cbd5e1')
    sheet.save(HERE / group / 'overview.png')


def main():
    limit_working_set()
    torch.set_num_threads(2); cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    main_report = read_json(RUN / 'report/validation_report.json')
    manifest = read_json(RUN / 'run.json')
    with (RUN / 'report/per_image_scores.csv').open(newline='', encoding='utf8') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in tuple(row):
            if key != 'filename':
                row[key] = int(row[key]) if key in ('tp', 'fp', 'fn', 'one_to_many', 'many_to_one') else float(row[key])
    mean = float(np.mean([r['pq'] for r in rows]))
    worst = sorted(rows, key=lambda r: (r['pq'], r['filename']))[:15]
    excluded = {r['filename'] for r in worst}
    medium = sorted((r for r in rows if r['filename'] not in excluded),
                    key=lambda r: (abs(r['pq']-mean), r['filename']))[:15]
    selected = [dict(group=group, **r) for group, values in (('medium', medium), ('worst', worst)) for r in values]
    assert len(selected) == len({r['filename'] for r in selected}) == 30
    selection = dict(mean_image_pq=mean, medium_rule='15 closest to arithmetic mean of all 106 image PQ scores, excluding worst 15',
                     worst_rule='15 lowest image PQ scores; filename ascending breaks ties',
                     mixed_model=main_report['mixed_model'], images=selected,
                     report_sha256=sha256(RUN / 'report/validation_report.json'),
                     checkpoint_and_code_sha256=main_report['provenance']['checkpoint_and_code_sha256'])
    for path, expected in selection['checkpoint_and_code_sha256'].items():
        assert sha256(path) == expected, path
    write_json(HERE / 'selection.json', selection)
    with (HERE / 'selected_scores.csv').open('w', newline='', encoding='utf8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
    device = torch.device('cuda')
    router, cutoff = load_router(RUN, device)
    models = load_models(RUN, device)
    for model in models:
        model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    saved = torch.load(RUN / 'filament_selector.pth', map_location='cpu', weights_only=True)
    state = saved['model']
    ranker = FilamentRanker(state['center'], state['scale'])
    ranker.load_state_dict(state); ranker.eval().requires_grad_(False)
    config = saved['configs'][selection['mixed_model']]
    reporting.MIXTURE = selection['mixed_model']
    post = read_json(RUN / 'postprocess.json')['winner']
    truth = truth_for(DrawingTargets(data.load_coco()), [r['filename'] for r in selected])
    original_masks = read_json(RUN / 'report/mixed_predictions.json')
    signature = hashlib.sha256((sha256(HERE / 'selection.json') + sha256(__file__)).encode()).hexdigest()
    for i, row in enumerate(selected, 1):
        group_dir = HERE / row['group']; group_dir.mkdir(exist_ok=True)
        stem = f'{row["group"]}_{Path(row["filename"]).stem}'
        verified = group_dir / f'{stem}.verified.json'
        done = verified.exists() and read_json(verified).get('signature') == signature
        if done and (group_dir / f'{stem}_walkthrough.png').exists() and (group_dir / f'{stem}_final.png').exists():
            print(f'{i}/30 {row["group"]} {row["filename"]}: verified [cached]', flush=True)
            continue
        image = data.load_gray(data.TRAIN_IMAGES / row['filename'])
        maps = predict_members(image, router, cutoff, models, device, manifest['settings']['batch_size'])
        candidates = build_candidates(maps, image, post)
        frame = RankedFrame(candidates, ranker.utility(candidates))
        masks = [m for m, _ in frame.select(config['cutoff'], config['edit_margin'])]
        expected = original_masks[row['filename']]
        assert sorted(m['counts'].decode('ascii') for m in masks) == sorted(m['counts'] for m in expected)
        actual = score({row['filename']: masks}, {row['filename']: truth[row['filename']]})
        assert abs(actual['pq']-row['pq']) < 1e-8
        render_row = dict(cutoff=config['cutoff'], edit_margin=config['edit_margin'], **row)
        path = reporting.walkthrough(render_row, image, maps, candidates, masks, truth[row['filename']],
                                     router, cutoff, device, group_dir)
        with Image.open(path) as picture:
            picture.verify()
        write_json(verified, dict(signature=signature, pq=actual['pq'], exact_masks_match=True))
        write_json(HERE / 'progress.json', dict(completed=i, total=30, last_file=row['filename']))
        print(f'{i}/30 {row["group"]} {row["filename"]}: PQ {actual["pq"]:.6f}, exact masks verified', flush=True)
    for group in ('medium', 'worst'):
        overview([r for r in selected if r['group'] == group], group)
    gallery(selection)
    (HERE / 'README.md').write_text(
        '# ANAlysis\n\n15 medium and 15 worst walkthroughs from the updated balanced-ridge Nightmare Spell run.\n\n'
        f'Mean image PQ across all 106 validation frames: {mean:.6f}. Medium examples are the 15 closest '
        'to this mean; worst examples are the 15 lowest PQ scores. Filename ascending breaks ties. '
        'All 30 files are distinct.\n\nEach walkthrough was freshly inferred with frozen weights and '
        'checked for exact agreement with the saved final masks and PQ. No training or tuning.\n\n'
        'Open `gallery.html` to browse both groups. Full walkthroughs, native-resolution overlays, '
        'and a 15-image overview are in `medium/` and `worst/`. `selected_scores.csv` lists all scores.\n', encoding='utf8')
    print('Completed:', HERE / 'gallery.html', flush=True)


if __name__ == '__main__':
    main()

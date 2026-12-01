"""Check counts, image integrity, score proofs, and local gallery links."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(value for key, value in attrs if key in ('src', 'href') and not value.startswith('#'))


def main():
    selection = json.loads((HERE / 'selection.json').read_text())
    assert len(selection['images']) == len({r['filename'] for r in selection['images']}) == 30
    assert sha(HERE.parent / 'report/validation_report.json') == selection['report_sha256']
    signature = hashlib.sha256((sha(HERE / 'selection.json') + sha(HERE / 'generate.py')).encode()).hexdigest()
    counts = {}
    for group in ('medium', 'worst'):
        rows = [r for r in selection['images'] if r['group'] == group]
        assert len(rows) == 15
        assert len(list((HERE / group).glob('*_walkthrough.png'))) == 15
        assert len(list((HERE / group).glob('*_final.png'))) == 15
        counts[group] = len(rows)
        for row in rows:
            stem = f'{group}_{Path(row["filename"]).stem}'
            proof = json.loads((HERE / group / f'{stem}.verified.json').read_text())
            assert proof['signature'] == signature and proof['exact_masks_match']
            assert abs(proof['pq'] - row['pq']) < 1e-8
        for path in (HERE / group).glob('*.png'):
            with Image.open(path) as picture:
                picture.verify()
    links = Links(); links.feed((HERE / 'gallery.html').read_text(encoding='utf8'))
    assert all((HERE / value).is_file() for value in links.links)
    result = dict(walkthroughs=counts, unique_frames=30, final_overlays=30,
                  group_overviews=2, all_pngs_valid=True, all_gallery_links_exist=True,
                  all_masks_and_scores_match_full_report=True, original_report_unchanged=True)
    (HERE / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

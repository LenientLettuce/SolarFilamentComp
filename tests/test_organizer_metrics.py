"""Regression cases against the organizer's direct mask/tensor computation."""
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from pipeline.evaluate import encode, score, sweep, METRIC
from pipeline.predict import probability_to_instances
from pipeline import evaluate, predict


def notebook_counts(drawings, predictions):
    """Independent full-mask implementation of the supplied notebook's PQ."""
    values = []
    tp = fp = fn = one = many = 0
    for drawing in drawings:
        if not drawing:  # Not discoverable from filament rows in GT CSV.
            continue
        if not predictions:
            fn += len(drawing)
            continue
        g = torch.tensor(np.stack(drawing), dtype=torch.float32).flatten(1)
        p = torch.tensor(np.stack(predictions), dtype=torch.float32).flatten(1)
        inter = g @ p.T
        iou = inter / (g.sum(1)[:, None] + p.sum(1)[None, :] - inter)
        hit = iou > .5
        values.extend(iou[hit].tolist())
        tp += int(hit.sum())
        fp += int((hit.sum(0) == 0).sum())
        fn += int((hit.sum(1) == 0).sum())
        one += int(((iou > 0).sum(1) >= 2).sum())
        many += int(((iou > 0).sum(0) >= 2).sum())
    denominator = tp + .5*fp + .5*fn
    return dict(pq=sum(values)/denominator if denominator else 0., tp=tp, fp=fp, fn=fn,
                one_to_many=one, many_to_one=many)


class OrganizerMetricTests(unittest.TestCase):
    def compare(self, drawings, predictions):
        actual = score({'x': [encode(p) for p in predictions]},
                       {'x': [[encode(g) for g in d] for d in drawings]})
        expected = notebook_counts(drawings, predictions)
        for key, value in expected.items():
            self.assertAlmostEqual(actual[key], value, places=12, msg=key)
        return actual

    def test_multiple_gt_partners_and_overlapping_predictions(self):
        a = np.zeros((16,16),bool); a[:10,:10] = True
        b = a.copy(); b[:2,:] = False
        result = self.compare([[a,b]], [a])
        self.assertEqual((result['tp'],result['fp'],result['fn']), (2,0,0))
        self.compare([[a]], [a,b])

    def test_strict_cutoff_empty_csv_entries_and_missing_predictions(self):
        a = np.ones((8,8),bool)
        half = a.copy(); half[4:] = False
        self.assertEqual(self.compare([[a]], [half])['tp'],0)
        self.assertEqual(self.compare([[]], [a])['fp'],0)
        self.assertEqual(self.compare([], [])['pq'],0)
        self.assertEqual(self.compare([[a]], [])['fn'],1)

    def test_pooling_and_positive_overlap_diagnostics(self):
        a=np.zeros((16,16),bool); a[:8,:8]=True
        b=np.zeros_like(a); b[7:12,7:12]=True
        self.compare([[a,b],[a],[]],[a,b])

    def test_sweep_against_notebook_for_all_candidates(self):
        prob=np.zeros((24,24),np.float32)
        prob[2:10,2:10]=.9
        prob[10:14,2:10]=.6
        a=prob>.7; b=prob>.5
        drawings=[[a,b],[b],[]]
        gt={'x':[[encode(g) for g in d] for d in drawings]}
        table=sweep({'x':prob},gt,[.5,.8],[0,70,200],[0,1])
        self.assertTrue((table.metric==METRIC).all())
        for row in table.to_dict('records'):
            masks=probability_to_instances(prob,row['threshold'],row['min_area'],row['close_px'])
            expected=notebook_counts(drawings,masks)
            for key,value in expected.items():
                self.assertAlmostEqual(row[key],value,places=12,msg=key)

    def test_evaluate_saves_organizer_winner_and_submission_reuses_it(self):
        prob=np.zeros((32,32),np.float32); prob[4:14,4:14]=.99
        gt={'x.jpeg':[[encode(prob>.5),encode(prob>.5)]]}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(evaluate,'load_checkpoint',return_value=(None,{})), \
                 patch.object(evaluate,'load_coco',return_value={}), \
                 patch.object(evaluate,'load_or_make_split',return_value={'val':['x.jpeg']}), \
                 patch.object(evaluate,'ground_truth',return_value=gt), \
                 patch.object(evaluate,'load_gray',return_value=np.zeros_like(prob,dtype=np.uint8)), \
                 patch.object(evaluate,'select_inference_mask',return_value=prob>.5), \
                 patch.object(evaluate,'predict_probability',side_effect=lambda *args, **kw:
                              (prob if kw['adaptive'] else np.zeros_like(prob), [])), \
                 patch('pipeline.report.validation_diagnostics'):
                evaluate.main(['--checkpoint','dummy','--out-dir',str(root),
                               '--thresholds','.8','--min-areas','120','--no-bridge'])
            settings=json.loads((root/'best_postprocess.json').read_text())
            final=json.loads((root/'instance_metrics.json').read_text())
            self.assertEqual(settings['metric'],METRIC)
            self.assertEqual(final['metric'],METRIC)
            self.assertEqual((final['tp'],final['fp'],final['fn']),(2,0,0))
            with patch.object(predict,'load_checkpoint',return_value=(None,{})), \
                 patch.object(predict,'list_images',return_value=[]), \
                 patch.object(predict,'predict_counts',return_value={}) as call:
                predict.main(['--checkpoint','dummy','--postprocess',str(root/'best_postprocess.json'),
                              '--out',str(root/'submission.csv')])
            self.assertEqual(call.call_args.args[3]['threshold'],.8)
            self.assertEqual(call.call_args.args[3]['min_area'],120)
            self.assertEqual(call.call_args.args[3]['small_mask'], {'min_area':100, 'mean_confidence':.95})
            self.assertEqual(call.call_args.kwargs['adaptive']['shift'], 64)


if __name__=='__main__': unittest.main()

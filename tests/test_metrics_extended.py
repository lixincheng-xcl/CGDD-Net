import numpy as np
import pytest
import torch
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
from cgddnet.metrics import binary_metrics, summarize
from cgddnet.inference import sliding_window


def test_overlap_and_pr_definitions_are_distinct():
    p = np.array([[.9, .8], [.2, .99]])
    y = np.array([[1, 0], [1, 0]])
    fov = np.array([[1, 1], [1, 0]])
    r = binary_metrics(p, y, fov)
    assert r['IoU_foreground'] == pytest.approx(1/3)
    assert r['IoU_background'] == 0
    assert r['mIoU_binary'] == pytest.approx(1/6)
    assert r['Precision'] == .5 and r['FPR'] == 1
    assert r['IoU_foreground'] == pytest.approx(r['F1']/(2-r['F1']))
    precision, recall, _ = precision_recall_curve(y[fov > 0], p[fov > 0])
    assert r['AP'] == pytest.approx(average_precision_score(y[fov > 0], p[fov > 0]))
    assert r['AUPRC_trapz'] == pytest.approx(auc(recall, precision))
    assert r['AP'] != pytest.approx(r['AUPRC_trapz'])


@pytest.mark.parametrize('name', ['target', 'fov'])
@pytest.mark.parametrize('bad', [np.nan, np.inf, -.1, .4])
def test_invalid_mask_values_are_rejected(name, bad):
    arrays = dict(target=np.ones((2, 2)), fov=np.ones((2, 2)))
    arrays[name][0, 0] = bad
    with pytest.raises(ValueError):
        binary_metrics(np.full((2, 2), .5), **arrays)


def test_byte_masks_and_boolean_masks_match():
    y = np.array([[True, False]])
    p = np.array([[.8, .2]])
    assert binary_metrics(p, y, np.ones_like(y)) == binary_metrics(p, y * 255, np.full_like(p, 255))


def test_undefined_metrics_remain_null():
    r = binary_metrics(np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2)), boundary_metrics=True)
    for name in ('SE', 'F1', 'IoU_foreground', 'Precision', 'mIoU_binary', 'AUC', 'AP', 'AUPRC_trapz', 'HD95_pixels'):
        assert r[name] is None
    assert r['IoU_background'] == 1
    assert summarize([r])['metrics']['HD95_pixels']['undefined_images'] == 1


def test_hd95_directional_pixel_definition():
    y = np.zeros((5, 5)); y[2, 1] = 1
    p = np.zeros((5, 5)); p[2, 3] = 1
    assert binary_metrics(p, y, np.ones_like(y), boundary_metrics=True)['HD95_pixels'] == 2
    assert binary_metrics(y, y, np.ones_like(y), boundary_metrics=True)['HD95_pixels'] == 0
    assert binary_metrics(p, y, np.ones_like(y))['HD95_pixels'] is None


@pytest.mark.parametrize('value', [np.nan, np.inf, -1, 2])
def test_invalid_threshold(value):
    with pytest.raises(ValueError):
        binary_metrics(np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2)), value)


def test_nonfinite_model_output_restores_training_mode():
    class BadModel(torch.nn.Module):
        def forward(self, x):
            return torch.full_like(x[:, :1], float('nan'))
    model = BadModel().train()
    with pytest.raises(FloatingPointError, match='non-finite'):
        sliding_window(model, np.zeros((1, 16, 16)), patch_size=16)
    assert model.training


@pytest.mark.parametrize('option', ['patch_size', 'stride', 'batch_size'])
def test_fractional_inference_sizes_fail_early(option):
    class Identity(torch.nn.Module):
        def forward(self, x):
            return x[:, :1]
    with pytest.raises(ValueError, match='integers'):
        sliding_window(Identity(), np.zeros((1, 16, 16)), **{option: 16.5})

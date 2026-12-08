"""Regression: resuming elsewhere must not silently lose the historical best."""
import json
from pathlib import Path
import pytest
import train


def test_resume_requires_original_output_directory(tmp_path, monkeypatch):
    config=Path(__file__).resolve().parents[1]/'configs/default.json'
    original=tmp_path/'original'; original.mkdir()
    checkpoint=original/'latest.pt'; checkpoint.touch()
    monkeypatch.setattr(train,'load_manifest',lambda *a: [])
    monkeypatch.setattr(train,'validate_splits',lambda *a: {})
    with pytest.raises(ValueError,match='original run directory'):
        train.main(['--config',str(config),'--train-manifest','train.json','--val-manifest','val.json',
                    '--output',str(tmp_path/'new_run'),'--resume',str(checkpoint),'--device','cpu'])


def test_early_stopped_run_does_not_train_another_epoch(tmp_path, monkeypatch):
    import torch
    from cgddnet.model import CGDDNet
    from cgddnet.runtime import capture_rng
    from cgddnet.schedule import WarmupCosine
    import math
    cfg = json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text())
    cfg['training']['early_stopping'] = 1
    path = tmp_path/'cfg.json'; path.write_text(json.dumps(cfg))
    run = tmp_path/'run'; run.mkdir()
    monkeypatch.setattr(train, 'load_manifest', lambda *a: [])
    monkeypatch.setattr(train, 'validate_splits', lambda *a: {})
    monkeypatch.setattr(train, 'sha256', lambda p: 'fixture')
    monkeypatch.setattr(train.shutil, 'copy2', lambda *a: None)
    def unexpected(*args, **kwargs):
        raise AssertionError('Completed early-stopped run must not sample another epoch')
    monkeypatch.setattr(train, 'PatchDataset', unexpected)
    model = CGDDNet(**cfg['model'])
    opt = cfg['training']
    optimizer = torch.optim.Adam(model.parameters(), lr=opt['lr'])
    steps = math.ceil(opt['patches_per_epoch']/opt['batch_size'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, WarmupCosine(
        opt['warmup_epochs']*steps, opt['restart_epochs']*steps,
        opt['restart_mult'], opt['warmup_start_factor'], opt['min_lr_factor']))
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 config=cfg, manifests={'train_sha256':'fixture','val_sha256':'fixture'},
                 epoch=1, best_auc=.8, best_epoch=1, patience=1, rng=capture_rng())
    for name in ('latest.pt', 'best.pt'):
        torch.save(state, run/name)
    train.main(['--config',str(path),'--train-manifest','train.json','--val-manifest','val.json',
                '--output',str(run),'--resume',str(run/'latest.pt'),'--device','cpu'])
    assert json.loads((run/'training_summary.json').read_text())['best_epoch'] == 1


def test_interrupted_training_matches_uninterrupted(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from PIL import Image
    cfg = json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text())
    cfg['model']['ablation'] = 'baseline'
    cfg['training'].update(epochs=2, batch_size=2, patch_size=16, patches_per_epoch=2,
                           early_stopping=0, warmup_epochs=1, restart_epochs=1)
    cfg['inference'].update(patch_size=16, stride=16, batch_size=2)
    config = tmp_path/'cfg.json'; config.write_text(json.dumps(cfg))
    rng = np.random.default_rng(42)
    records = []
    for i in range(3):
        image = rng.integers(0, 256, (16, 16), dtype=np.uint8)
        label = np.zeros((16, 16), dtype=np.uint8); label[:, 3+i:6+i] = 255
        Image.fromarray(image).save(tmp_path/f'image{i}.png')
        Image.fromarray(label).save(tmp_path/f'label{i}.png')
        records.append(dict(id=f'case-{i}', image=f'image{i}.png', label=f'label{i}.png'))
    for name, cases in [('train', records[:2]), ('val', records[2:])]:
        (tmp_path/f'{name}.json').write_text(json.dumps({'records':cases}))
    common = ['--config', str(config), '--train-manifest', str(tmp_path/'train.json'),
              '--val-manifest', str(tmp_path/'val.json'), '--device', 'cpu']
    complete, resumed = tmp_path/'complete', tmp_path/'resumed'
    train.main(common + ['--output', str(complete)])
    original = train.evaluate_records
    calls = 0
    def interrupt_second_validation(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('synthetic interruption')
        return original(*args, **kwargs)
    monkeypatch.setattr(train, 'evaluate_records', interrupt_second_validation)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        train.main(common + ['--output', str(resumed)])
    monkeypatch.setattr(train, 'evaluate_records', original)
    train.main(common + ['--output', str(resumed), '--resume', str(resumed/'latest.pt')])
    a = torch.load(complete/'latest.pt', weights_only=True, map_location='cpu')
    b = torch.load(resumed/'latest.pt', weights_only=True, map_location='cpu')
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
    assert a['scheduler'] == b['scheduler']
    assert (complete/'history.csv').read_text() == (resumed/'history.csv').read_text()

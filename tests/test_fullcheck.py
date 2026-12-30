import importlib
import shlex
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'preprocess'))
from test_mafn import cfg, frame, vocab, model_for, batch_for, call_model
from self_attention.config import PretrainedConfig
from self_attention.dataset import AdAppMaskDatasetABC, AdAppMaskDatasetABC_finetune
from self_attention.modelf import ABCN, pretraining_loss, finetuning_loss


def test_default_512_model_forward_backward(frame, vocab):
    config = yaml.safe_load((ROOT / 'script/run_abcn.yaml').read_text())
    config['embedding']['app_vocab_size'] = len(vocab)
    config['autoencoder']['app_vocab_size'] = len(vocab)
    config['encoder']['max_position_embeddings'] = 512
    row = frame.iloc[:1].copy()
    times = pd.date_range('2023-01-06 00:00:00', periods=1024, freq='min').strftime('%Y-%m-%d %H:%M:%S').tolist()
    row.loc[0, 'open_seq'] = ','.join(str(2 + index % 4) for index in range(1024))
    row.loc[0, 'open_time'] = ','.join(times)
    row.loc[0, 'open_cate'] = ','.join(str(1 + index % 3) for index in range(1024))
    row.loc[0, 'install_seq'] = ','.join(['a'] * 512)
    row.loc[0, 'install_time'] = ','.join(times[:512])
    row.loc[0, 'install_cate'] = ','.join(['1'] * 512)
    model = ABCN(PretrainedConfig(**config['encoder']), config['autoencoder'], config)
    data = batch_for(AdAppMaskDatasetABC(row, vocab, config))
    assert data[1].shape == data[8].shape == (1, 512)
    assert data[5].sum() == data[9].sum() == 512
    outputs = call_model(model, data)
    assert outputs[2].shape == (1, 64)
    loss = pretraining_loss(outputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(model.codebook.weight.grad).all()
    assert model.codebook.weight.grad.abs().sum() > 0
    optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['learning_rate'])
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_category_disabled(cfg, frame, vocab):
    cfg['train']['with_cate'] = False
    data = batch_for(AdAppMaskDatasetABC(frame.drop(columns=['open_cate']), vocab, cfg))
    model = model_for(cfg)
    out = model(*data[:7], *data[8:12], bc_time_ids=data[12], bc_cate_ids=None, observed_app_mask=data[14])
    assert torch.isfinite(pretraining_loss(out))


def test_finetune_without_app(cfg, frame, vocab):
    cfg['finetune']['use_app'] = False
    data = batch_for(AdAppMaskDatasetABC_finetune(frame.drop(columns=['app']), vocab, cfg))
    model = model_for(cfg).set_finetune()
    out = call_model(model, data, finetune=True)
    assert out[10].shape == (3, 1)
    loss = finetuning_loss(out)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.encoder.parameters())


@pytest.mark.parametrize('kind', ['single_launch', 'all_apps_seen', 'no_install', 'no_uninstall'])
def test_sparse_semantic_and_launch_boundaries(cfg, frame, vocab, kind):
    row = frame.iloc[:1].copy()
    if kind == 'single_launch':
        for name in ('open_seq', 'open_time', 'open_cate'):
            row.loc[0, name] = row.loc[0, name].split(',')[0]
    elif kind == 'all_apps_seen':
        row.loc[0, 'pack_keep_name'] = ','.join(k for k in vocab if k not in ('pad', 'unk'))
    else:
        prefix = 'install' if kind == 'no_install' else 'uninstall'
        for suffix in ('seq', 'time', 'cate'):
            row.loc[0, prefix + '_' + suffix] = 'unk'
    model = model_for(cfg)
    data = batch_for(AdAppMaskDatasetABC(row, vocab, cfg))
    outputs = call_model(model, data)
    assert torch.isfinite(pretraining_loss(outputs))
    if kind != 'single_launch':
        assert outputs[10] == 0
    else:
        assert data[9].sum() == 0
        assert data[10].sum().item() == pytest.approx(1)
    pretraining_loss(outputs).backward()


def test_truncation_preserves_future_targets_and_seen_mask(cfg, frame, vocab):
    row = frame.iloc[:1].copy()
    apps = [str(2 + i) for i in range(14)]
    row.loc[0, 'open_seq'] = ','.join(apps)
    row.loc[0, 'open_time'] = ','.join(pd.date_range('2022-12-25', periods=14).strftime('%Y-%m-%d'))
    row.loc[0, 'open_cate'] = ','.join(['1'] * 14)
    data = AdAppMaskDatasetABC(row, vocab, cfg)[0]
    assert data[8].tolist() == list(map(int, apps[:7][-6:]))
    assert torch.equal(data[10].gt(0).nonzero().flatten(), torch.tensor(list(map(int, apps[7:]))))
    assert data[14][list(map(int, apps))].all()
    assert data[10].sum().item() == pytest.approx(1)


def test_checkpoint_preserves_predictions(cfg, frame, vocab, tmp_path):
    model = model_for(cfg).eval()
    data = batch_for(AdAppMaskDatasetABC(frame, vocab, cfg, is_training=False))
    path = tmp_path / 'model.pt'
    torch.save(model, path)
    loaded = ABCN.from_pretrained(path).eval()
    with torch.no_grad():
        before = call_model(model, data, predict=True)
        after = call_model(loaded, data, predict=True)
    for a, b in zip(before[:3], after[:3]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize('training', [False, True])
def test_31_user_negatives_have_no_self_or_duplicates(cfg, monkeypatch, training):
    model = model_for(cfg).train(training)
    long, short = torch.randn(40, 8), torch.randn(40, 8)
    expected = long @ model.user_discriminator @ short.T / model.user_temperature
    saved = []
    real = F.cross_entropy
    def capture(logits, targets):
        saved.append(logits.detach())
        return real(logits, targets)
    monkeypatch.setattr(F, 'cross_entropy', capture)
    loss = model.cl_loss(long, short)
    assert torch.isfinite(loss)
    logits = saved[0]
    assert logits.shape == (40, 32)
    torch.testing.assert_close(logits[:, 0], expected.diag())
    for index in range(40):
        assert not logits[index, 1:].eq(expected[index, index]).any()
        assert logits[index, 1:].unique().numel() == 31


@pytest.mark.parametrize('module_name', ['gen_abcn_kw_embs', 'gen_abcn_mp_ng_embs'])
def test_real_two_worker_embedding_export(cfg, frame, vocab, module_name):
    module = importlib.import_module(module_name)
    dataset = AdAppMaskDatasetABC(frame, vocab, cfg, is_training=False)
    model = model_for(cfg).eval()
    exported = module.predict(model, dataset, batch_size=2)
    with torch.no_grad():
        expected = call_model(model, batch_for(dataset), predict=True)
    for table, tensor in zip(exported, expected[:3]):
        np.testing.assert_allclose(table.to_numpy(), tensor.numpy(), rtol=1e-5, atol=1e-6)


def test_real_preprocess_filter_time(tmp_path):
    module = importlib.import_module('pre4new_bc')
    source = tmp_path / 'raw.csv'
    target = tmp_path / 'window.csv'
    pd.DataFrame([dict(imei='u', pack_name='<1>'.join(['old', 'first', 'last', 'future']),
                       client_time='<1>'.join(['2023-02-14', '2023-02-15', '2023-02-28', '2023-03-01']))]).to_csv(source, sep='	', index=False)
    module.filter_time(str(source), str(target), '2023-02-28')
    output = pd.read_csv(target, sep='	', dtype=str)
    assert output.loc[0, 'pack_name'] == 'first<1>last'
    assert output.loc[0, 'client_time'] == '2023-02-15<1>2023-02-28'


@pytest.mark.parametrize('name', ['mp_train.sh', 'mp_finetune.sh', 'mp_predict.sh', 'predict.sh', 'data_pre.sh', 'draw_png.sh'])
def test_launcher_python_target_exists(name):
    lines = (ROOT / 'script' / name).read_text().splitlines()
    lines = [line for line in lines if line.strip().startswith('falcon submit')]
    assert len(lines) == 1
    args = shlex.split(lines[0])
    target = args[args.index('-r') + 1]
    target = ROOT / target.removeprefix('/home/notebook/code/personal/appseq/')
    assert target.is_file(), str(target)

def test_finetune_flag_and_unlabeled_prediction(cfg, frame, vocab):
    cfg['finetune']['flag'] = True
    model = model_for(cfg).eval()
    assert model.is_finetune
    data = batch_for(AdAppMaskDatasetABC_finetune(frame, vocab, cfg))
    data[11] = None
    with torch.no_grad():
        outputs = call_model(model, data, finetune=True)
    assert outputs[10].shape == (3, 1)
    assert outputs[11] is None
    assert torch.isfinite(outputs[10]).all()


@pytest.mark.parametrize('missing', ['bc_time_ids', 'bc_cate_ids'])
def test_model_rejects_missing_launch_metadata(cfg, frame, vocab, missing):
    model = model_for(cfg)
    data = batch_for(AdAppMaskDatasetABC(frame, vocab, cfg))
    meta = dict(bc_time_ids=data[12], bc_cate_ids=data[13], observed_app_mask=data[14])
    meta[missing] = None
    with pytest.raises(ValueError, match='required'):
        model(*data[:7], *data[8:12], **meta)

def test_all_python_files_compile_with_declared_encoding():
    failures = []
    paths = sorted(path for folder in ('src', 'preprocess', 'downstream', 'script', 'tests')
                   for path in (ROOT / folder).rglob('*.py'))
    for path in paths:
        name = str(path.relative_to(ROOT))
        try:
            compile(path.read_bytes(), name, 'exec')
        except Exception as exc:
            failures.append((name, str(exc)))
    assert not failures, failures

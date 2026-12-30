import copy
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from self_attention.config import PretrainedConfig
from self_attention.dataset import AdAppMaskDatasetABC, AdAppMaskDatasetABC_finetune, get_appcnt_dist
from self_attention.modelf import ABCN, pretraining_loss, finetuning_loss


@pytest.fixture
def cfg():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / 'script/run_abcn.yaml').read_text())
    config['max_seq_len'] = 6
    for key in ('app_emb_dim', 'start_time_emb_dim', 'type_vocab_emb_dim', 'cate_emb_dim', 'codeword_dim'):
        config['embedding'][key] = 8
    config['embedding']['app_vocab_size'] = 16
    config['embedding']['codebook_size'] = 4
    config['embedding']['cate_vocab_size'] = 5
    config['encoder'].update(hidden_size=8, intermediate_size=16, num_attention_heads=2,
                             num_hidden_layers=1, max_position_embeddings=6,
                             hidden_dropout_prob=0, attention_probs_dropout_prob=0)
    config['trans_encoder'].update(hidden_size=8, intermediate_size=16, num_attention_heads=2,
                                   num_hidden_layers=1, hidden_dropout_prob=0,
                                   attention_probs_dropout_prob=0)
    config['autoencoder'].update(app_vocab_size=16, hidden_sizes=[8, 4], loss_pos_weight=2)
    config['finetune']['mlp_hidden_units'] = [8, 4]
    config['contrastive'].update(neg_num=31, sample_len=3)
    return config


@pytest.fixture
def frame():
    rows = []
    for index in range(3):
        rows.append(dict(imei=str(index), pack_keep_name='a,b', install_seq='a,c',
                         install_time='2023-01-01 00:00:00,2023-01-02 00:00:00',
                         install_cate='1,2', uninstall_seq='d',
                         uninstall_time='2023-01-03 00:00:00', uninstall_cate='3',
                         open_seq='2,3,4,4,5,5',
                         open_time='2023-01-01,2023-01-02,2023-01-03,2023-01-04,2023-01-05,2023-01-06',
                         open_cate='1,2,2,2,3,3', cutoff_date='20230107', age='2', app='a', label=index % 2))
    return pd.DataFrame(rows)


@pytest.fixture
def vocab():
    return {'pad': 0, 'unk': 1, **{chr(97 + index): index + 2 for index in range(14)}}


def model_for(cfg):
    torch.manual_seed(7)
    return ABCN(PretrainedConfig(**cfg['encoder']), cfg['autoencoder'], cfg)


def batch_for(dataset):
    return [torch.stack([dataset[index][column] for index in range(len(dataset))])
            for column in range(len(dataset[0]))]


def call_model(model, batch, finetune=False, predict=False):
    if finetune:
        return model(*batch[:12], predict=predict, bc_time_ids=batch[12], bc_cate_ids=batch[13], observed_app_mask=batch[14])
    return model(*batch[:7], *batch[8:12], predict=predict, bc_time_ids=batch[12], bc_cate_ids=batch[13], observed_app_mask=batch[14])


def test_distribution_targets_and_chronological_inputs(cfg, frame, vocab):
    data = AdAppMaskDatasetABC(frame, vocab, cfg)[0]
    assert data[8].tolist() == [2, 3, 4, 0, 0, 0]
    assert data[9].tolist() == [1, 1, 1, 0, 0, 0]
    expected = torch.tensor([np.log(2), np.log(3)])
    torch.testing.assert_close(data[10][[4, 5]], (expected / expected.sum()).float())
    assert data[2].tolist() == [2, 2, 3, 0, 0, 0]
    assert data[12][0] < data[12][2]
    assert data[13][:3].tolist() == [1, 2, 2]
    assert get_appcnt_dist([0, 0, 1]) == {}


def test_inference_and_finetune_use_all_launches(cfg, frame, vocab):
    inference = AdAppMaskDatasetABC(frame, vocab, cfg, is_training=False)[0]
    downstream = AdAppMaskDatasetABC_finetune(frame, vocab, cfg)[0]
    assert inference[8].tolist() == [2, 3, 4, 4, 5, 5]
    assert inference[10].sum() == 0
    assert downstream[7].tolist() == inference[8].tolist()
    assert downstream[10].item() == vocab['a']
    assert downstream[11].item() == 0


def test_quantization_forward_and_gradients(cfg):
    model = model_for(cfg)
    inputs = torch.randn(3, 8)
    output, loss = model.quantize(inputs, model.long_projection)
    projected = model.long_projection(inputs)
    ids = torch.cdist(projected, model.codebook.weight).argmin(1)
    torch.testing.assert_close(output, model.codebook(ids))
    (output.sum() + loss).backward()
    assert model.long_projection.weight.grad.abs().sum() > 0
    assert model.codebook.weight.grad.abs().sum() > 0
    long, short = torch.randn(3, 8), torch.randn(3, 8)
    fused, _ = model.fuse(long, short)
    torch.testing.assert_close(fused, model.quantize(long, model.long_projection)[0] + model.quantize(short, model.short_projection)[0])


def test_bilinear_user_contrast_matches_paper(cfg):
    model = model_for(cfg).eval()
    long, short = torch.randn(3, 8), torch.randn(3, 8)
    expected = F.cross_entropy((long @ model.user_discriminator @ short.T) / model.user_temperature, torch.arange(3))
    torch.testing.assert_close(model.cl_loss(long, short), expected)
    assert model.cl_loss(long[:1], short[:1]) == 0


def test_distribution_loss_uses_target_support(cfg):
    model = model_for(cfg)
    interest = torch.randn(2, 8)
    targets = torch.zeros(2, 16)
    targets[0, 3] = 0.3
    targets[0, 4] = 0.7
    logits = model.distribution_projection(interest)[0] @ model.app_embedding.weight.T
    expected = -(torch.tensor([0.3, 0.7]) * logits[[3, 4]].log_softmax(0)).sum()
    torch.testing.assert_close(model.distribution_loss(interest, targets), expected)
    assert model.distribution_loss(interest, targets * 0) == 0


def test_pretraining_forward_backward(cfg, frame, vocab):
    model = model_for(cfg)
    data = batch_for(AdAppMaskDatasetABC(frame, vocab, cfg))
    outputs = call_model(model, data)
    assert len(outputs) == 11
    assert outputs[2].shape == (3, 8)
    assert outputs[5] == outputs[7] == 0
    loss = pretraining_loss(outputs)
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in (model.codebook.weight, model.long_projection.weight,
                      model.short_projection.weight, model.user_discriminator,
                      model.bc_encoder.layers[0].parameters().__next__()):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_finetune_freezes_backbone_and_updates_ifm(cfg, frame, vocab):
    model = model_for(cfg).set_finetune().train()
    data = batch_for(AdAppMaskDatasetABC_finetune(frame.iloc[:1], vocab, cfg))
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    outputs = call_model(model, data, finetune=True)
    assert len(outputs) == 12
    assert outputs[10].shape == (1, 1)
    loss = finetuning_loss(outputs)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer = torch.optim.SGD((parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.1)
    optimizer.step()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    assert not torch.equal(model.codebook.weight, before['codebook.weight'])
    assert not torch.equal(model.long_projection.weight, before['long_projection.weight'])
    assert not model.encoder.training
    assert not model.bc_encoder.training
    first = call_model(model, data, finetune=True)[2]
    second = call_model(model, data, finetune=True)[2]
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_empty_histories_are_finite(cfg, frame, vocab):
    row = frame.iloc[:1].copy()
    for column in ('pack_keep_name', 'install_seq', 'install_time', 'install_cate',
                   'uninstall_seq', 'uninstall_time', 'uninstall_cate', 'open_seq', 'open_time', 'open_cate'):
        row[column] = 'unk'
    model = model_for(cfg).eval()
    data = batch_for(AdAppMaskDatasetABC(row, vocab, cfg))
    outputs = call_model(model, data)
    assert torch.isfinite(pretraining_loss(outputs))
    assert torch.isfinite(outputs[2]).all()
    prediction = call_model(model, data, predict=True)
    assert prediction[3:] == (None,) * 8


@pytest.mark.parametrize('module', ['run_abcn_mp_nkw', 'run_abcn_mp_adT1', 'finetune_abcn_mp_ad', 'gen_abcn_kw_embs', 'gen_abcn_mp_ng_embs'])
def test_entrypoints_import(module):
    importlib.import_module(module)


def test_training_and_eval_use_same_objective(cfg, frame, vocab):
    args = SimpleNamespace(n_gpu=0, device=torch.device('cpu'), eval=SimpleNamespace(per_gpu_batch_size=3))
    dataset = AdAppMaskDatasetABC(frame, vocab, cfg)
    model = model_for(cfg).eval()
    for module in ('run_abcn_mp_nkw', 'run_abcn_mp_adT1'):
        with torch.no_grad():
            actual = importlib.import_module(module).evaluate(args, model, dataset)['eval_loss']
            expected = pretraining_loss(call_model(model, batch_for(dataset))).item()
        assert actual == pytest.approx(expected)


def test_new_checkpoint_roundtrip(cfg, tmp_path):
    model = model_for(cfg).eval()
    path = tmp_path / 'model.pt'
    torch.save(model, path)
    loaded = ABCN.from_pretrained(path)
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], tensor)
    assert ABCN.from_pretrained(path, finetune=True).is_finetune

def test_semantic_samples_exclude_all_observed_apps(cfg, frame, vocab):
    model = model_for(cfg).eval()
    data = batch_for(AdAppMaskDatasetABC(frame, vocab, cfg))
    collected = []
    encode_set = model.encode_set
    def capture(ids, mask, action):
        collected.append((ids.clone(), mask.clone(), action))
        return encode_set(ids, mask, action)
    model.encode_set = capture
    loss = model.semantic_loss(data[0], data[1], data[2], data[5], data[8], data[9], data[6], data[14])
    unseen_ids, unseen_mask, _ = collected[2]
    for row in range(unseen_ids.size(0)):
        assert not data[14][row, unseen_ids[row, unseen_mask[row]]].any()
        assert unseen_ids[row, unseen_mask[row]].gt(1).all()
    install, uninstall = encode_set(collected[0][0], collected[0][1], 2), encode_set(collected[1][0], collected[1][1], 3)
    unseen = encode_set(unseen_ids, unseen_mask, 2)
    expected = ((install @ uninstall.T / model.semantic_temperature).logsumexp(1)
                - (install * unseen).sum(1) / model.semantic_temperature).mean()
    torch.testing.assert_close(loss, expected)


def test_padding_does_not_change_interests(cfg, frame, vocab):
    model = model_for(cfg).eval()
    data = batch_for(AdAppMaskDatasetABC(frame, vocab, cfg))
    original = call_model(model, data, predict=True)
    changed = [item.clone() for item in data]
    for column in (1, 2, 3, 4):
        changed[column][data[5].eq(0)] = 2
    for column in (8, 12, 13):
        changed[column][data[9].eq(0)] = 2
    updated = call_model(model, changed, predict=True)
    for left, right in zip(original[:3], updated[:3]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_pretraining_loss_can_be_optimized(cfg, frame, vocab):
    model = model_for(cfg).eval()
    data = batch_for(AdAppMaskDatasetABC(frame, vocab, cfg))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    initial = pretraining_loss(call_model(model, data)).item()
    for _ in range(20):
        optimizer.zero_grad()
        loss = pretraining_loss(call_model(model, data))
        loss.backward()
        optimizer.step()
    final = pretraining_loss(call_model(model, data)).item()
    assert np.isfinite(final)
    assert final < initial


def test_missing_launch_metadata_is_not_silently_filled(cfg, frame, vocab):
    without_time = frame.drop(columns=['open_time'])
    with pytest.raises(ValueError, match='equal lengths'):
        AdAppMaskDatasetABC(without_time, vocab, cfg)[0]
    without_cate = frame.drop(columns=['open_cate'])
    with pytest.raises(ValueError, match='open_cate'):
        AdAppMaskDatasetABC(without_cate, vocab, cfg)[0]
    mapped = copy.deepcopy(cfg)
    mapped['app_cate_map'] = {'2': 1, '3': 2, '4': 2, '5': 3}
    assert AdAppMaskDatasetABC(without_cate, vocab, mapped)[0][13][:3].tolist() == [1, 2, 2]


@pytest.mark.parametrize('module', ['pre4new_bc', 'pre4gy_open', 'pre4hpjy_open', 'pre4ng_open', 'pre4ad_open'])
def test_preprocess_keeps_launch_time_and_category(module, frame, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocess'))
    source = frame.drop(columns=['open_seq', 'open_time', 'open_cate'])
    source_path, launch_path = tmp_path / 'ae.csv', tmp_path / 'launch.csv'
    source.to_csv(source_path, sep='	', index=False)
    launch = frame[['imei', 'open_seq', 'open_time', 'open_cate']].copy()
    if module != 'pre4ad_open':
        launch.rename(columns={'open_seq': 'pack_name', 'open_time': 'client_time', 'open_cate': 'pack_cate'}, inplace=True)
    launch.to_csv(launch_path, sep='	', index=False)
    importlib.import_module(module).merge_sp_ae_bc(str(source_path), [str(launch_path)], str(tmp_path) + '/', 1)
    merged = pd.read_csv(tmp_path / 'abcn_train_0.csv', sep='	', dtype=str)
    assert {'open_seq', 'open_time', 'open_cate'}.issubset(merged.columns)
    assert merged.iloc[0]['open_time'] == frame.iloc[0]['open_time']
    assert merged.iloc[0]['open_cate'] == frame.iloc[0]['open_cate']


def test_finetune_evaluation_uses_supervised_objective(cfg, frame, vocab):
    args = SimpleNamespace(n_gpu=0, device=torch.device('cpu'), eval=SimpleNamespace(per_gpu_batch_size=3))
    dataset = AdAppMaskDatasetABC_finetune(frame, vocab, cfg)
    model = model_for(cfg).set_finetune().eval()
    with torch.no_grad():
        actual = importlib.import_module('finetune_abcn_mp_ad').evaluate(args, model, dataset)['eval_loss']
        expected = finetuning_loss(call_model(model, batch_for(dataset), finetune=True)).item()
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize('module_name', ['gen_abcn_kw_embs', 'gen_abcn_mp_ng_embs'])
def test_embedding_export_runs_without_grad(cfg, frame, vocab, monkeypatch, module_name):
    module = importlib.import_module(module_name)
    monkeypatch.setattr(module, 'DataLoader', lambda dataset, sampler, batch_size, num_workers:
                        torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=batch_size, num_workers=0))
    dataset = AdAppMaskDatasetABC(frame, vocab, cfg, is_training=False)
    model = model_for(cfg).eval()
    grad_modes = []
    handle = model.register_forward_pre_hook(lambda *_: grad_modes.append(torch.is_grad_enabled()))
    exported = module.predict(model, dataset, batch_size=2)
    handle.remove()
    assert grad_modes == [False, False]
    with torch.no_grad():
        expected = call_model(model, batch_for(dataset), predict=True)[:3]
    for actual, target in zip(exported, expected):
        assert isinstance(actual, pd.DataFrame)
        np.testing.assert_allclose(actual.to_numpy(), target.numpy(), rtol=1e-5, atol=1e-6)


def test_semantic_negative_count_matches_config(cfg, frame, vocab):
    cfg['contrastive']['neg_num'] = 2
    model = model_for(cfg).eval()
    data = batch_for(AdAppMaskDatasetABC(frame, vocab, cfg))
    collected = []
    encode_set = model.encode_set
    def capture(ids, mask, action):
        value = encode_set(ids, mask, action)
        collected.append(value)
        return value
    model.encode_set = capture
    actual = model.semantic_loss(data[0], data[1], data[2], data[5], data[8], data[9], data[6], data[14])
    install, uninstall, unseen = collected
    expected = ((install @ uninstall[:2].T / 0.1).logsumexp(1) - (install * unseen).sum(1) / 0.1).mean()
    torch.testing.assert_close(actual, expected)
    model.train()
    assert torch.isfinite(model.semantic_loss(data[0], data[1], data[2], data[5], data[8], data[9], data[6], data[14]))


@pytest.mark.parametrize('filename', ['run_abcn.yaml', 'finetune_abcn.yaml', 'gen_abcn.yaml'])
def test_default_configuration_matches_paper(filename):
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / 'script' / filename).read_text())
    assert config['max_seq_len'] == 512
    assert config['embedding']['app_emb_dim'] == config['embedding']['codeword_dim'] == 64
    assert config['embedding']['codebook_size'] == 32
    for key in ('encoder', 'trans_encoder'):
        assert config[key]['num_hidden_layers'] == config[key]['num_attention_heads'] == 2
    assert config['contrastive']['temperature'] == 0.1
    assert config['contrastive']['neg_num'] == 31
    assert config['train']['learning_rate'] == 0.01
    assert config['train']['per_gpu_batch_size'] * config['train']['n_gpu'] == 256


def test_dataset_time_windows_and_full_long_sequence(cfg, frame, vocab):
    row = frame.iloc[:1].copy()
    row.loc[0, 'open_seq'] = '6,2,3,7'
    row.loc[0, 'open_time'] = '2022-12-24,2022-12-25,2023-01-07,2023-01-08'
    row.loc[0, 'open_cate'] = '1,1,2,3'
    row.loc[0, 'install_seq'] = 'a,b,c,d,e,f,g'
    row.loc[0, 'install_time'] = '2022-10-06,2022-10-07,2022-11-01,2022-12-01,2023-01-01,2023-01-02,2023-01-07'
    row.loc[0, 'install_cate'] = '1,1,1,1,1,1,1'
    row.loc[0, 'uninstall_seq'] = 'h'
    row.loc[0, 'uninstall_time'] = '2023-01-08'
    data = batch_for(AdAppMaskDatasetABC(row, vocab, cfg, is_training=False))
    assert data[8][0, data[9][0].bool()].tolist() == [2, 3]
    assert data[1][0, data[5][0].bool()].tolist() == [3, 4, 5, 6, 7, 8]
    assert data[14][0, [6, 7, 9]].all()
    outputs = call_model(model_for(cfg).eval(), data, predict=True)
    assert torch.isfinite(outputs[2]).all()


@pytest.mark.parametrize('module_name', ['pre4new_bc', 'pre4gy_open', 'pre4hpjy_open', 'pre4ng_open', 'pre4ad_open'])
def test_preprocess_two_week_window(module_name):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocess'))
    module = importlib.import_module(module_name)
    separator = '<i>' if module_name == 'pre4ad_open' else '<1>'
    packs = [separator.join(['old', 'first', 'last', 'future'])]
    times = [separator.join(['2023-02-14', '2023-02-15', '2023-02-28', '2023-03-01'])]
    actual = module.filter_time_process((['u'], packs, times, 20230215, 20230228))
    assert actual == [['u'], [separator.join(['first', 'last'])], [separator.join(['2023-02-15', '2023-02-28'])]]


@pytest.mark.parametrize('module_name', ['pre4new_bc', 'pre4gy_open', 'pre4hpjy_open', 'pre4ng_open', 'pre4ad_open'])
def test_preprocess_does_not_invent_or_pretruncate_launches(module_name, tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocess'))
    module = importlib.import_module(module_name)
    vocab_path = tmp_path / 'vocab.json'
    vocab_path.write_text(json.dumps({'pad': 0, 'unk': 1, 'a': 2}))
    monkeypatch.setattr(module, 'open', lambda *args, **kwargs: vocab_path.open('r'), raising=False)
    separator = '<i>' if module_name == 'pre4ad_open' else '<1>'
    sparse = module.filter_user_process((['u'], ['a'], ['2023-02-15']))
    if module_name in ('pre4ad_open', 'pre4gy_open'):
        assert sparse == ['u\t2\t2023-02-15\n']
    else:
        assert sparse == []
    output = module.filter_user_process((['u'], [separator.join(['a'] * 520)], [separator.join(['2023-02-15'] * 520)]))
    assert len(output[0].split('\t')[1].split(',')) == 520

def test_training_early_stopping_initializes():
    from utils import EarlyStopping
    stop = EarlyStopping(patience=2)
    stop(1.0)
    stop(2.0)
    stop(3.0)
    assert stop.early_stop


def test_multi_gpu_export_has_no_unconditional_debug_abort():
    import ast
    module = importlib.import_module('gen_abcn_mp_ng_embs')
    tree = ast.parse(Path(module.__file__).read_text())
    worker = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main_worker')
    assert not any(isinstance(node, ast.Assert) for node in worker.body)

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import CustomBertModel
from .config import PretrainedConfig
from .mlp import DNN, PredictionLayer
from base.transformer import TransformerEncoder
from base.merge_input import DropLayerNorm, MergePositionEmbedding


class AutoEncoderLayer(nn.Module):
    def __init__(self, conf):
        super().__init__()
        sizes = conf['hidden_sizes'] + conf['hidden_sizes'][:-1][::-1]
        layers = []
        for d_in, d_out in zip(sizes[:-1], sizes[1:]):
            layer = nn.Linear(d_in, d_out)
            nn.init.kaiming_normal_(layer.weight, a=0.1)
            layers.extend([layer, nn.LeakyReLU(0.1)])
        self.feedforward = nn.ModuleList(layers)

    def forward(self, inputs):
        for layer in self.feedforward:
            inputs = layer(inputs)
        return inputs


class ABCN(nn.Module):
    def __init__(self, pretrained_config, autoencoder_config, common_config, dae_noise=0.1):
        super().__init__()
        pretrained_config = copy.deepcopy(pretrained_config)
        pretrained_config.max_position_embeddings = max(
            pretrained_config.max_position_embeddings, common_config['max_seq_len'] + 1)
        self.pretrained_config = pretrained_config
        self.autoencoder_config = autoencoder_config
        self.common_config = common_config
        emb = common_config['embedding']
        hidden_size = emb['app_emb_dim']
        code_size = emb['codeword_dim']
        vocab_size = emb['app_vocab_size']
        self.encoder = CustomBertModel(pretrained_config)
        decoder_config = copy.deepcopy(pretrained_config)
        decoder_config.is_decoder = True
        self.decoder = CustomBertModel(decoder_config)
        self.autoencoder = AutoEncoderLayer(autoencoder_config)
        self.dae_noise = autoencoder_config.get('noise_level', dae_noise)
        self.app_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.time_embedding = nn.Embedding(emb['start_time_vocab_size'], emb['start_time_emb_dim'], padding_idx=0)
        self.type_embedding = nn.Embedding(emb['type_vocab_size'] + 1, emb['type_vocab_emb_dim'], padding_idx=0)
        self.cate_embedding = nn.Embedding(emb['cate_vocab_size'], emb['cate_emb_dim'], padding_idx=0)
        self.codebook = nn.Embedding(emb['codebook_size'], code_size)
        for layer in (self.app_embedding, self.time_embedding, self.type_embedding, self.cate_embedding, self.codebook):
            nn.init.normal_(layer.weight, std=0.05)
            if layer.padding_idx is not None:
                with torch.no_grad():
                    layer.weight[layer.padding_idx].zero_()
        self.dae_input_layer_bias = nn.Parameter(torch.zeros(hidden_size))
        self.vocab_ouput_layer = nn.Linear(hidden_size, vocab_size)
        self.vocab_ouput_layer.weight = self.app_embedding.weight
        nn.init.zeros_(self.vocab_ouput_layer.bias)
        self.distribution_projection = nn.Linear(hidden_size, hidden_size)
        self.long_projection = nn.Linear(hidden_size, code_size)
        self.short_projection = nn.Linear(hidden_size, code_size)
        self.user_discriminator = nn.Parameter(torch.empty(hidden_size, hidden_size))
        nn.init.xavier_uniform_(self.user_discriminator)
        self.merge_embedding = MergePositionEmbedding(
            hidden_size=hidden_size,
            max_position_embeddings=common_config['max_seq_len'] + 1,
            initializer_range=common_config['trans_encoder']['initializer_range'],
            full_pass=False,
        )
        self.dropNorm = DropLayerNorm(
            hidden_size=hidden_size,
            hidden_dropout_prob=common_config['trans_encoder']['hidden_dropout_prob'],
            layer_norm_eps=common_config['trans_encoder']['layer_norm_eps'],
            initializer_range=common_config['trans_encoder']['initializer_range'],
        )
        self.bc_encoder = TransformerEncoder(common_config['trans_encoder'])
        self.with_cate = common_config['train']['with_cate']
        contrastive = common_config.get('contrastive', {})
        self.cons_neg_num = contrastive.get('neg_num', 31)
        self.cons_sample_num = contrastive.get('sample_len', 5)
        self.semantic_temperature = contrastive.get('temperature', 0.1)
        self.user_temperature = contrastive.get('user_temperature', self.semantic_temperature)
        self.commitment_cost = common_config.get('vq', {}).get('commitment_cost', 0.25)
        self.use_app = common_config['finetune'].get('use_app', True)
        dnn_units = common_config['finetune']['mlp_hidden_units']
        dnn_input = code_size + (hidden_size if self.use_app else 0)
        self.dnn = DNN(dnn_input, dnn_units)
        self.dnn_linear = nn.Linear(dnn_units[-1], 1, bias=False)
        self.out = PredictionLayer()
        self.is_finetune = False
        if common_config['finetune']['flag']:
            self.set_finetune()

    def set_finetune(self, enabled=True):
        self.is_finetune = enabled
        trainable = ('long_projection.', 'short_projection.', 'codebook.', 'dnn.', 'dnn_linear.', 'out.')
        for name, param in self.named_parameters():
            param.requires_grad_(not enabled or name.startswith(trainable))
        self.train(self.training)
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.is_finetune:
            for module in (self.encoder, self.decoder, self.autoencoder, self.merge_embedding, self.dropNorm, self.bc_encoder):
                module.eval()
        return self

    @classmethod
    def from_pretrained(cls, path, map_location='cpu', finetune=False):
        saved = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(saved.pretrained_config, saved.autoencoder_config, saved.common_config)
        state = saved.state_dict()
        current = model.state_dict()
        model.load_state_dict({name: value for name, value in state.items()
                               if name in current and value.shape == current[name].shape}, strict=False)
        return model.to(saved.app_embedding.weight.device).set_finetune(finetune)

    @staticmethod
    def masked_mean(hidden, mask):
        weights = mask.to(hidden.dtype).unsqueeze(-1)
        return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)

    def quantize(self, interest, projection):
        projected = projection(interest)
        distances = projected.square().sum(-1, keepdim=True) - 2 * projected @ self.codebook.weight.T
        distances = distances + self.codebook.weight.square().sum(-1).unsqueeze(0)
        code = self.codebook(distances.argmin(-1))
        transferred = projected + (code - projected).detach()
        loss = F.mse_loss(code, projected.detach()) + self.commitment_cost * F.mse_loss(projected, code.detach())
        return transferred, loss

    def fuse(self, long_interest, short_interest):
        long_emb, long_loss = self.quantize(long_interest, self.long_projection)
        short_emb, short_loss = self.quantize(short_interest, self.short_projection)
        return long_emb + short_emb, long_loss + short_loss

    def encode(self, keep_ids, app_ids, type_ids, app_time_ids, masks,
               bc_app_ids, bc_masks, bc_time_ids, bc_cate_ids):
        normalized = F.normalize(keep_ids.float(), dim=1)
        normalized = F.dropout(normalized, p=self.dae_noise, training=self.training and not self.is_finetune)
        retention = normalized @ self.app_embedding.weight + self.dae_input_layer_bias
        long_input = self.app_embedding(app_ids.long()) + self.time_embedding(app_time_ids.long())
        long_input = long_input + self.type_embedding(type_ids.long())
        retention_type = self.type_embedding(torch.ones_like(masks[:, :1], dtype=torch.long))
        long_input = torch.cat([retention.unsqueeze(1) + retention_type, long_input], dim=1)
        long_mask = torch.cat([torch.ones_like(masks[:, :1]), masks], dim=1)
        long_hidden, long_interest = self.encoder(attention_mask=long_mask.float(), inputs_embeds=long_input)[:2]
        short_input = self.app_embedding(bc_app_ids.long()) + self.time_embedding(bc_time_ids.long())
        if self.with_cate:
            short_input = short_input + self.cate_embedding(bc_cate_ids.long())
        short_input = torch.cat([retention.unsqueeze(1), short_input], dim=1)
        short_mask = torch.cat([torch.ones_like(bc_masks[:, :1]), bc_masks], dim=1)
        short_input = self.dropNorm(self.merge_embedding(embs=short_input))
        short_hidden = self.bc_encoder(short_input, attention_mask=short_mask.float())[0]
        short_interest = self.masked_mean(short_hidden, short_mask)
        return long_interest, short_interest, retention, long_hidden, long_mask

    def distribution_loss(self, short_interest, targets):
        targets = targets.to(short_interest.dtype)
        valid = targets.sum(1).gt(0)
        if not valid.any():
            return short_interest.sum() * 0
        logits = self.distribution_projection(short_interest) @ self.app_embedding.weight.T
        support = targets.gt(0)
        log_probs = F.log_softmax(logits[valid].masked_fill(~support[valid], float('-inf')), dim=1)
        return -(targets[valid] * log_probs.masked_fill(~support[valid], 0)).sum(1).mean()

    def cl_loss(self, long_interest, short_interest):
        batch_size = long_interest.size(0)
        if batch_size < 2:
            return (long_interest.sum() + short_interest.sum()) * 0
        scores = (long_interest @ self.user_discriminator @ short_interest.T) / self.user_temperature
        count = min(self.cons_neg_num, batch_size - 1)
        rows = torch.arange(batch_size, device=scores.device)
        candidates = (rows[:, None] + torch.arange(1, batch_size, device=scores.device)) % batch_size
        if self.training:
            order = torch.rand(batch_size, batch_size - 1, device=scores.device).argsort(1)[:, :count]
            candidates = candidates.gather(1, order)
        else:
            candidates = candidates[:, :count]
        columns = torch.cat([rows[:, None], candidates], dim=1)
        return F.cross_entropy(scores.gather(1, columns), torch.zeros_like(rows))

    def encode_set(self, ids, mask, action_type):
        safe_mask = mask.bool().clone()
        empty = ~safe_mask.any(1)
        safe_mask[empty, 0] = True
        inputs = self.app_embedding(ids.long()) + self.type_embedding(torch.full_like(ids, action_type))
        inputs = inputs * mask.unsqueeze(-1)
        hidden = self.encoder(attention_mask=safe_mask.float(), inputs_embeds=inputs)[0]
        return self.masked_mean(hidden, mask)

    def semantic_loss(self, keep_ids, app_ids, type_ids, masks, bc_app_ids, bc_masks, mask_label_ids, observed_app_mask=None):
        original_ids = torch.where(mask_label_ids.ge(0), mask_label_ids, app_ids).long()
        install_mask = masks.bool() & type_ids.eq(2) & original_ids.gt(1)
        uninstall_mask = masks.bool() & type_ids.eq(3) & original_ids.gt(1)
        install = self.encode_set(original_ids, install_mask, 2)
        uninstall = self.encode_set(original_ids, uninstall_mask, 3)
        unseen_ids = torch.zeros(original_ids.size(0), self.cons_sample_num, dtype=torch.long, device=original_ids.device)
        unseen_mask = torch.zeros_like(unseen_ids, dtype=torch.bool)
        for row in range(original_ids.size(0)):
            available = keep_ids[row].eq(0).clone() if observed_app_mask is None else ~observed_app_mask[row].bool()
            available[:2] = False
            available[original_ids[row][masks[row].bool()]] = False
            available[bc_app_ids[row][bc_masks[row].bool()].long()] = False
            candidates = available.nonzero(as_tuple=True)[0]
            if self.training:
                candidates = candidates[torch.randperm(candidates.numel(), device=candidates.device)]
            count = min(candidates.numel(), self.cons_sample_num)
            unseen_ids[row, :count] = candidates[:count]
            unseen_mask[row, :count] = True
        unseen = self.encode_set(unseen_ids, unseen_mask, 2)
        valid = install_mask.any(1) & unseen_mask.any(1)
        negatives = uninstall_mask.any(1)
        if not valid.any() or not negatives.any():
            return (install.sum() + uninstall.sum() + unseen.sum()) * 0
        positive = (install[valid] * unseen[valid]).sum(-1) / self.semantic_temperature
        negative = install[valid] @ uninstall[negatives].T / self.semantic_temperature
        count = min(self.cons_neg_num, negative.size(1))
        if self.training:
            columns = torch.rand_like(negative).argsort(1)[:, :count]
            negative = negative.gather(1, columns)
        else:
            negative = negative[:, :count]
        return (torch.logsumexp(negative, dim=1) - positive).mean()

    def forward(self, keep_ids, app_ids, type_ids, app_time_ids, app_cate_ids, masks,
                mask_label_ids, bc_app_ids, bc_masks, bc_label_dist, age, labels=None,
                predict=False, bc_time_ids=None, bc_cate_ids=None, observed_app_mask=None):
        if bc_time_ids is None or (self.with_cate and bc_cate_ids is None):
            raise ValueError('bc_time_ids and bc_cate_ids are required for app-launch modeling')
        long_interest, short_interest, retention, long_hidden, long_mask = self.encode(
            keep_ids, app_ids, type_ids, app_time_ids, masks,
            bc_app_ids, bc_masks, bc_time_ids, bc_cate_ids,
        )
        fusion_emb, vq_loss = self.fuse(long_interest, short_interest)
        zero = fusion_emb.sum() * 0
        if self.is_finetune:
            features = fusion_emb
            if self.use_app:
                features = torch.cat([self.app_embedding(age.long()).reshape(age.size(0), -1), fusion_emb], dim=-1)
            logits = self.dnn_linear(self.dnn(features))
            y_pred = self.out(logits.clone())
            down_loss = None if labels is None else F.binary_cross_entropy(y_pred.reshape(-1), labels.float().reshape(-1))
            return long_interest, short_interest, fusion_emb, zero, zero, zero, vq_loss, zero, zero, zero, y_pred, down_loss
        if predict:
            return (long_interest, short_interest, fusion_emb) + (None,) * 8
        dae_logits = self.autoencoder(retention) @ self.app_embedding.weight.T
        dae_loss = F.binary_cross_entropy_with_logits(
            dae_logits, keep_ids.float(),
            pos_weight=keep_ids.new_tensor(self.autoencoder_config['loss_pos_weight']),
        )
        decoder_input = self.time_embedding(app_time_ids.long()) + self.type_embedding(type_ids.long())
        decoder_input = torch.cat([long_interest.unsqueeze(1), decoder_input], dim=1)
        decoder_hidden = self.decoder(
            attention_mask=long_mask.float(), inputs_embeds=decoder_input,
            encoder_hidden_states=long_hidden, encoder_attention_mask=long_mask.float(),
        )[0][:, 1:]
        valid = masks.bool()
        targets = torch.where(mask_label_ids.ge(0), mask_label_ids, app_ids).long()
        decoder_loss = F.cross_entropy(self.vocab_ouput_layer(decoder_hidden[valid]), targets[valid]) if valid.any() else decoder_hidden.sum() * 0
        bc_loss = self.distribution_loss(short_interest, bc_label_dist)
        user_loss = self.cl_loss(long_interest, short_interest)
        semantic_loss = self.semantic_loss(keep_ids, app_ids, type_ids, masks, bc_app_ids, bc_masks, mask_label_ids, observed_app_mask)
        return long_interest, short_interest, fusion_emb, dae_loss, decoder_loss, zero, vq_loss, zero, bc_loss, user_loss, semantic_loss


def pretraining_loss(outputs):
    return sum(outputs[index] for index in (3, 4, 6, 8, 9, 10))


def finetuning_loss(outputs):
    return outputs[11] + outputs[6]

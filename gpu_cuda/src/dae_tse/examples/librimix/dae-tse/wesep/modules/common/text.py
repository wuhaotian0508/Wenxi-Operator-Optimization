import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

import os
import yaml
from collections import OrderedDict
from threading import RLock

import torchaudio.compliance.kaldi as kaldi

from kce.model.AEDKWSASRPhone import AEDKWSASRPhone
import kce.model.NetModules as NM


def get_asr_encoder(conf: dict):
    model_name = conf.pop('model_name')
    model_dict = {
        'TCASREncoder': TCASREncoder,
    }
    return model_dict[model_name](**conf)


class TCASREncoder(nn.Module):
    def __init__(self, checkpoint_path: str, fnn: dict, multi_task: bool = False, spksInTrain: int = 251,
                 backbone_freeze: bool = True, model_config_path: str = None,
                 frontend_config_path: str = None, eps: float = 1e-5,
                 keyword_cache_size: int = 128):
        super().__init__()

        # wav -> fbank
        self.frontend = kaldi.fbank
        self.model_config_path = model_config_path
        self.frontend_config_path = frontend_config_path
        self.frontend_conf = self.load_frontend(checkpoint_path, frontend_config_path)
        self.frame_shift_s = float(self.frontend_conf.get("frame_shift", 10)) / 1000.0

        # load & freeze TC-ASR model
        self.tcasr_encoder = self.load_checkpoint(checkpoint_path, model_config_path)
        if backbone_freeze:
            for param in self.tcasr_encoder.parameters():
                param.requires_grad = False
        self.keyword_cache_size = max(0, int(keyword_cache_size))
        self._keyword_cache = OrderedDict()
        self._keyword_cache_lock = RLock()

        # adapter
        num_layer = fnn['num_layer']
        if num_layer == 1:
            self.fnn = nn.Sequential(*[
                nn.Linear(fnn['input_dim'], fnn['output_dim']),
            ])
        else:
            self.fnn = []
            for _ in range(num_layer - 1):
                self.fnn.extend([
                    nn.Linear(fnn['input_dim'], fnn['input_dim']),
                ])
            self.fnn.extend([
                nn.Linear(fnn['input_dim'], fnn['output_dim']),
            ])
            self.fnn = nn.Sequential(*self.fnn)

        # mutli_task: predict speaker
        self.multi_task = multi_task
        if multi_task:
            self.spk_proj = nn.Linear(fnn['output_dim'], spksInTrain)

    def _apply(self, fn):
        result = super()._apply(fn)
        self.clear_keyword_cache()
        return result

    def train(self, mode=True):
        if mode:
            self.clear_keyword_cache()
        return super().train(mode)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.clear_keyword_cache()
        return result

    def clear_keyword_cache(self):
        with self._keyword_cache_lock:
            self._keyword_cache.clear()

    @staticmethod
    def _keyword_cache_key(kw_label, kw_len):
        labels = kw_label.detach().to(device="cpu", dtype=torch.long).contiguous()
        lengths = kw_len.detach().to(device="cpu", dtype=torch.long).contiguous()
        return (tuple(labels.shape), bytes(labels.numpy()), tuple(lengths.shape), bytes(lengths.numpy()))

    def _prepare_keyword_states(self, kw_label, kw_len):
        cacheable = self.keyword_cache_size > 0 and not self.training and not torch.is_grad_enabled()
        key = self._keyword_cache_key(kw_label, kw_len) if cacheable else None
        if key is not None:
            with self._keyword_cache_lock:
                cached = self._keyword_cache.get(key)
                if cached is not None:
                    self._keyword_cache.move_to_end(key)
                    return cached

        kw_mask = ~NM.make_mask(kw_len).unsqueeze(1)
        kw_emb = self.tcasr_encoder.phn_emb(kw_label.to(torch.long))
        kw_emb = self.tcasr_encoder.keyword_input_projection(kw_emb)
        kw_emb = self.tcasr_encoder.keyword_pe_module(kw_emb)
        kw_emb = self.tcasr_encoder.forward_transformer(
            self.tcasr_encoder.keyword_transformer, kw_emb, attention_mask=kw_mask,
            return_attention=False)
        entry = (kw_emb, kw_mask, self.tcasr_encoder.prepare_cross_kv_cache(kw_emb))
        if key is not None:
            with self._keyword_cache_lock:
                self._keyword_cache[key] = entry
                self._keyword_cache.move_to_end(key)
                while len(self._keyword_cache) > self.keyword_cache_size:
                    self._keyword_cache.popitem(last=False)
        return entry

    def load_frontend(self, checkpoint_path, frontend_config_path=None) -> dict:
        checkpoint_path = os.path.expanduser(checkpoint_path)
        exp_dir = os.path.dirname(checkpoint_path)
        config_file = frontend_config_path or "{}/data.yaml".format(exp_dir)
        if os.path.exists(config_file):
            data_config = yaml.load(open(config_file), Loader=yaml.FullLoader)
            return data_config["speech_config"]["feats_config"]
        return {"frame_length": 25, "frame_shift": 10, "num_mel_bins": 80}

    def load_checkpoint(self, checkpoint_path, model_config_path=None) -> nn.Module:
        checkpoint_path = os.path.expanduser(checkpoint_path)
        exp_dir = os.path.dirname(checkpoint_path)
        config_file = model_config_path or "{}/model.yaml".format(exp_dir)
        model_config = yaml.load(open(config_file), Loader=yaml.FullLoader)
        state = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        state_dict = state.get("model", state.get("models", [state])[0])
        # The bilingual KCE trainer builds the speaker head from the actual
        # manifests, so its class count can differ from the base YAML.
        spk_weight = state_dict.get("sv_ce_crit.linear_project.weight")
        if spk_weight is not None and "sv_net_config" in model_config:
            model_config["sv_net_config"]["num_classes"] = int(spk_weight.shape[0])
        model = AEDKWSASRPhone(**model_config)
        current = model.state_dict()
        compatible = {k: v for k, v in state_dict.items()
                      if k in current and current[k].shape == v.shape}
        model.load_state_dict(compatible, strict=False)
        for module in model.modules():
            if isinstance(module, (NM.MultiHeadAtt, NM.MultiHeadCrossAtt)):
                module.fuse_for_inference()
        return model

    def forward(self, wav_input: torch.Tensor, text_input: list,
                return_attention: bool = False, attn_layer: int = -1,
                return_time_cue: bool = False):
        fbank = [self.frontend(_.unsqueeze(0), **self.frontend_conf) for _ in wav_input]
        fbank_len = torch.tensor([_.shape[0] for _ in fbank])
        fbank = pad_sequence(fbank, batch_first=True)
        fbank_len = fbank_len.to(fbank.device)

        if return_attention or return_time_cue:
            sph_emb, attn_pack = self.forward_tcasr(
                (fbank, fbank_len), text_input,
                return_attention=return_attention, attn_layer=attn_layer,
                return_time_cue=return_time_cue)
        else:
            sph_emb = self.forward_tcasr((fbank, fbank_len), text_input)
            attn_pack = None

        pooled_sph_emb = self.forward_pooling(sph_emb)  # B, D
        speaker_emb = self.fnn(pooled_sph_emb)

        if self.multi_task:
            speaker_pred = self.spk_proj(speaker_emb)
        else:
            speaker_pred = None

        if return_attention or return_time_cue:
            return speaker_emb, speaker_pred, attn_pack
        return speaker_emb, speaker_pred

    def forward_tcasr(self, wav_input, text_input, return_attention: bool = False,
                      attn_layer: int = -1, return_time_cue: bool = False):
        sph_input, sph_len = wav_input
        kw_label, kw_len = text_input
        b, t, d = sph_input.size()

        sph_len = NM.BaseConv.compute_dim_reduction(sph_len, 3, 2, 0, 1)
        sph_len = NM.BaseConv.compute_dim_reduction(sph_len, 3, 2, 0, 1)
        sph_mask = ~NM.make_mask(sph_len).unsqueeze(1)
        kw_emb, kw_mask, cross_kv_cache = self._prepare_keyword_states(kw_label, kw_len)
        cross_mask = ~NM.combine_mask(sph_mask.squeeze(1), kw_mask.squeeze(1), 1)

        # embedding
        sph_emb = self.tcasr_encoder.au_conv(sph_input.unsqueeze(1))
        b, c, t, d = sph_emb.size()
        sph_emb = self.tcasr_encoder.au_conv_trans(sph_emb.transpose(1, 2).contiguous().view(b, t, c * d))
        sph_emb = self.tcasr_encoder.speech_input_projection(sph_emb)
        # add position embedding
        sph_emb = self.tcasr_encoder.speech_pe_module(sph_emb)
        # analyse=True is required: speaker emb uses sph_emb_list[-2]
        sph_emb, (sph_att_scores, sph_emb_list) = self.tcasr_encoder.forward_transformer(
            self.tcasr_encoder.speech_transformer,
            sph_emb,
            attention_mask=sph_mask,
            cross_hidden_states=(
                kw_emb, kw_emb, cross_mask
            ),
            cross_kv_cache=cross_kv_cache,
            analyse=True,
            return_attention=return_attention or return_time_cue,
        )

        '''
            sph_att_scores: dict, with range(batch_size) as key,
                list[layer] of [n_head, T_speech, T_kw]
            sph_emb_list:   dict, with range(batch_size) as key
        '''
        sph_emb_list = sph_emb_list[0]  # omit repeated sph_emb

        if self.tcasr_encoder.use_sv:
            sph_emb = self.tcasr_encoder.sv_ce_crit.forward_pooling(sph_emb_list, sph_len)
        else:
            sph_emb = sph_emb_list[-2]

        if not return_attention and not return_time_cue:
            return sph_emb

        n_layers = len(sph_att_scores[0])
        layer_idx = attn_layer if attn_layer >= 0 else n_layers + attn_layer
        att_list = []
        time_cue_list = []
        if return_time_cue:
            # Preserve the KCE speech sequence instead of pooling over time.
            # The speech states already contain keyword-conditioned cross-attention.
            layer_states = torch.stack(sph_emb_list)  # [L, B, T, D]
            if self.tcasr_encoder.use_sv:
                indices = self.tcasr_encoder.sv_ce_crit.layer_indices.to(layer_states.device).long()
                layer_states = layer_states[indices]
                if self.tcasr_encoder.sv_ce_crit.pooling_type == 'learnable_weights':
                    weights = self.tcasr_encoder.sv_ce_crit.weight
                    if self.tcasr_encoder.sv_ce_crit.use_softmax:
                        weights = torch.softmax(weights, dim=-1)
                    time_hidden = sum(w * v for w, v in zip(weights, layer_states))
                else:
                    time_hidden = layer_states.mean(dim=0)
            else:
                time_hidden = layer_states[-2]
            time_cue = self.fnn(time_hidden)  # [B, T, 128]
        for bidx in range(b):
            t_len = int(sph_len[bidx].item())
            k_len = int(kw_len[bidx].item())
            att = sph_att_scores[bidx][layer_idx][:, :t_len, :k_len]
            att = att.mean(dim=0).detach().cpu()
            att_list.append(att)
            if return_time_cue:
                time_cue_list.append(time_cue[bidx, :t_len])

        attn_pack = {
            "attention": att_list,  # list of [T, K]
            "attention_map": att_list,  # alias
            "speech_len": sph_len.detach().cpu(),
            "kw_len": kw_len.detach().cpu(),
            "kw_label": kw_label.detach().cpu(),
            "frame_shift_s": self.frame_shift_s,
            "layer_idx": layer_idx,
        }
        if return_time_cue:
            attn_pack["time_cue"] = time_cue_list
        return sph_emb, attn_pack

    def forward_pooling(self, sph_emb: torch.Tensor):
        if self.tcasr_encoder.use_sv:     # B x D
            return sph_emb
        pooled_sph_emb = sph_emb.mean(dim=1)    # B, T_max, D
        # select emb, not all
        return pooled_sph_emb   # B, D

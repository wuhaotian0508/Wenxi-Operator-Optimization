import torch
import torch.nn as nn
import kce.model.NetModules as NM

att_dict = {
    'MultiHeadCrossAtt': NM.MultiHeadCrossAtt,
    'MultiHeadAtt': NM.MultiHeadAtt,
}

class AEDKWSASRPhone(nn.Module):
    def __init__(
        self,
        audio_net_config: dict,
        kw_net_config: dict,
        num_audio_block: int = 8,
        num_kw_block: int = 3,
        loss_weight: dict = None,
        sv_net_config: dict = None,
        **kwargs,
    ):
        super(AEDKWSASRPhone, self).__init__()

        # audio config
        au_input_trans_config = audio_net_config['input_trans']
        au_transformer_config = audio_net_config['transformer_config']
        au_self_att = att_dict[au_transformer_config['self_att']]
        au_self_att_cofing = au_transformer_config['self_att_config']
        au_cross_att = att_dict[au_transformer_config['cross_att']]
        au_cross_att_config = au_transformer_config['corss_att_config']
        au_feed_forward_config = au_transformer_config['feed_forward_config']
        au_hidden_dim = au_transformer_config['size']
        au_conv_config = au_transformer_config['conv_config']

        # vocab config
        kw_input_trans_config = kw_net_config['input_trans']
        num_phn_token = kw_net_config['num_phn_token']
        kw_transformer_config = kw_net_config['transformer_config']
        kw_self_att = att_dict[kw_transformer_config['self_att']]
        kw_self_att_cofing = kw_transformer_config['self_att_config']
        kw_feed_forward_config = kw_transformer_config['feed_forward_config']
        kw_hidden_dim = kw_transformer_config['size']

        # audio net
        self.au_conv = nn.Sequential(
            nn.Conv2d(1, au_hidden_dim, 3, 2),
            nn.ReLU(),
            nn.Conv2d(au_hidden_dim, au_hidden_dim, 3, 2),
            nn.ReLU(),
        )
        self.num_mel_bins = audio_net_config.get('num_mel_bins', 80)
        self.au_conv_trans = nn.Linear(
            au_hidden_dim * (((self.num_mel_bins - 1) // 2 - 1) // 2), au_hidden_dim)

        self.speech_input_projection = NM.FNNBlock(**au_input_trans_config)
        self.speech_pe_module = NM.PositionalEncoding(au_hidden_dim)
        self.speech_transformer = nn.ModuleList([
            NM.TransformerLayer(
                size=au_hidden_dim,
                self_att=au_self_att(**au_self_att_cofing),
                cross_att=au_cross_att(**au_cross_att_config),
                feed_forward=NM.FNNBlock(**au_feed_forward_config),
                macaron_layer=NM.FNNBlock(**au_feed_forward_config),
                conv_layer=NM.DepthWiseConv(**au_conv_config),
            ) for _ in range(num_audio_block)
        ])

        # kw net
        self.phn_emb = NM.WordEmbedding(
            num_tokens=num_phn_token, dim=kw_transformer_config['size'])
        self.keyword_pe_module = NM.PositionalEncoding(kw_hidden_dim)
        self.keyword_input_projection = NM.FNNBlock(**kw_input_trans_config)
        self.keyword_transformer = nn.ModuleList([
            NM.TransformerLayer(
                size=kw_hidden_dim,
                self_att=kw_self_att(**kw_self_att_cofing),
                feed_forward=NM.FNNBlock(**kw_feed_forward_config),
            ) for _ in range(num_kw_block)
        ])
        if kw_hidden_dim != au_hidden_dim:
            self.kw_au_link = nn.Linear(kw_hidden_dim, au_hidden_dim)
        else:
            self.kw_au_link = nn.Identity()

        self.loss_weight = loss_weight

        phn_ctc_conf = {
            'num_tokens': num_phn_token,
            'front_output_size': au_hidden_dim,
        }
        self.asr_phn_criterion = NM.CTC(**phn_ctc_conf)

        self.use_sv = False
        if sv_net_config:
            self.sv_ce_crit = NM.CE(**sv_net_config)
            self.use_sv = True

    def forward_transformer(self, transformer_module, hidden_states,
                            attention_mask=None, cross_hidden_states=None,
                            cross_kv_cache=None, analyse=False, print_mask=False,
                            return_attention=True):
        if analyse:
            batch_size = hidden_states.size(0)
            attentions = {i: [] for i in range(batch_size)}
            all_hidden_states = {i: [] for i in range(batch_size)}

        if cross_kv_cache is not None and len(cross_kv_cache) != len(transformer_module):
            raise ValueError(
                "cross_kv_cache must contain one (K, V) pair per transformer layer"
            )

        for layer_idx, transformer_layer in enumerate(transformer_module):
            layer_cache = None if cross_kv_cache is None else cross_kv_cache[layer_idx]
            hidden_states, attention = transformer_layer(
                hidden_states, attention_mask,
                cross_input=cross_hidden_states, print_mask=print_mask,
                cross_kv_cache=layer_cache,
                return_attention=return_attention,
            )
            if not analyse:
                continue
            if attention is not None:
                for batch_idx, att in enumerate(attention):
                    attentions[batch_idx].append(att)
            for batch_idx in range(batch_size):
                all_hidden_states[batch_idx].append(hidden_states)

        if analyse:
            return hidden_states, (attentions, all_hidden_states)
        return hidden_states

    def prepare_cross_kv_cache(self, keyword_feature):
        """Project keyword states once per speech cross-attention layer."""
        return [
            layer.cross_att.project_kv(keyword_feature, keyword_feature)
            for layer in self.speech_transformer
        ]

    def forward(self, input_data):
        sph_input, sph_len, phn_label, phn_len, kw_label, kw_len, target, sv_target, *_ = input_data

        sph_len = NM.BaseConv.compute_dim_reduction(sph_len, 3, 2, 0, 1)
        sph_len = NM.BaseConv.compute_dim_reduction(sph_len, 3, 2, 0, 1)
        sph_mask = ~NM.make_mask(sph_len).unsqueeze(1)
        kw_mask = ~NM.make_mask(kw_len).unsqueeze(1)
        cross_mask = ~NM.combine_mask(sph_mask.squeeze(1), kw_mask.squeeze(1), 1)

        speech_feature = self.au_conv(sph_input.unsqueeze(1))
        b, c, t, d = speech_feature.size()
        speech_feature = self.au_conv_trans(
            speech_feature.transpose(1, 2).contiguous().view(b, t, c * d))
        speech_feature = self.speech_input_projection(speech_feature)
        keyword_feature = self.phn_emb(kw_label.to(torch.long))
        keyword_feature = self.keyword_input_projection(keyword_feature)

        speech_feature = self.speech_pe_module(speech_feature)
        keyword_feature = self.keyword_pe_module(keyword_feature)

        target = target.squeeze()

        keyword_feature = self.forward_transformer(
            self.keyword_transformer, keyword_feature, attention_mask=kw_mask)

        speech_feature, (att_scores, sph_emb_list) = self.forward_transformer(
            self.speech_transformer, speech_feature,
            attention_mask=sph_mask,
            cross_hidden_states=(keyword_feature, keyword_feature, cross_mask),
            analyse=True)

        phn_ctc_loss, phn_asr_hyp = self.asr_phn_criterion(
            speech_feature, phn_label, sph_len, phn_len, return_hyp=True)

        total_loss = phn_ctc_loss * self.loss_weight['phn_ctc']
        detail_loss = {'phn_ctc_loss': phn_ctc_loss.clone().detach()}

        if self.use_sv:
            sph_emb_list = sph_emb_list[0]
            sv_ce_loss = self.sv_ce_crit(sph_emb_list, sph_len, sv_target, target)
            total_loss += sv_ce_loss * self.loss_weight['sv_ce']
            detail_loss['sv_ce_loss'] = sv_ce_loss
            with torch.no_grad():
                pooled = self.sv_ce_crit.forward_pooling(sph_emb_list, sph_len)
                logits = self.sv_ce_crit.linear_project(pooled)
                valid = target > 0
                if valid.any():
                    detail_loss['sv_acc'] = (
                        logits[valid].argmax(dim=-1) == sv_target[valid]
                    ).float().mean()
                else:
                    detail_loss['sv_acc'] = logits.new_zeros(())

        return total_loss, detail_loss

    def forward_attention(self, sph_input, sph_len, kw_label, kw_len, attn_layer=-1):
        """Return differentiable keyword-to-speech attention maps.

        ``sph_input`` is a padded Kaldi fbank tensor (B, T, F). The returned
        list contains one map per sample with shape (K, T), averaged over
        attention heads. Unlike ``evaluate``, gradients are preserved so a
        path-margin loss can update the KCE.
        """
        sph_len = sph_len.to(sph_input.device)
        kw_len = kw_len.to(sph_input.device)
        sph_len_reduced = NM.BaseConv.compute_dim_reduction(sph_len, 3, 2, 0, 1)
        sph_len_reduced = NM.BaseConv.compute_dim_reduction(sph_len_reduced, 3, 2, 0, 1)
        sph_mask = ~NM.make_mask(sph_len_reduced).unsqueeze(1)
        kw_mask = ~NM.make_mask(kw_len).unsqueeze(1)
        cross_mask = ~NM.combine_mask(sph_mask.squeeze(1), kw_mask.squeeze(1), 1)

        speech_feature = self.au_conv(sph_input.unsqueeze(1))
        b, c, t, d = speech_feature.size()
        speech_feature = self.au_conv_trans(
            speech_feature.transpose(1, 2).contiguous().view(b, t, c * d))
        speech_feature = self.speech_input_projection(speech_feature)
        keyword_feature = self.phn_emb(kw_label.to(torch.long))
        keyword_feature = self.keyword_input_projection(keyword_feature)
        speech_feature = self.speech_pe_module(speech_feature)
        keyword_feature = self.keyword_pe_module(keyword_feature)
        keyword_feature = self.forward_transformer(
            self.keyword_transformer, keyword_feature, attention_mask=kw_mask)
        _, (att_scores, _) = self.forward_transformer(
            self.speech_transformer, speech_feature,
            attention_mask=sph_mask,
            cross_hidden_states=(keyword_feature, keyword_feature, cross_mask),
            analyse=True)
        n_layers = len(att_scores[0])
        layer_idx = attn_layer if attn_layer >= 0 else n_layers + attn_layer
        maps = []
        for bidx in range(b):
            t_len = int(sph_len_reduced[bidx].item())
            k_len = int(kw_len[bidx].item())
            # [heads, T, K] -> [K, T], preserving gradients.
            maps.append(att_scores[bidx][layer_idx][:, :t_len, :k_len].mean(dim=0).transpose(0, 1))
        return maps

    @torch.no_grad()
    def evaluate(self, input_data):
        sph_input, sph_len, phn_label, phn_len, kw_label, kw_len, kws_target = input_data

        sph_len = NM.BaseConv.compute_dim_reduction(sph_len, 3, 2, 0, 1)
        sph_len = NM.BaseConv.compute_dim_reduction(sph_len, 3, 2, 0, 1)
        b, t, d = sph_input.size()
        sph_mask = ~NM.make_mask(sph_len).unsqueeze(1)
        kw_mask = ~NM.make_mask(kw_len).unsqueeze(1)
        cross_mask = ~NM.combine_mask(sph_mask.squeeze(1), kw_mask.squeeze(1), 1)

        speech_feature = self.au_conv(sph_input.unsqueeze(1))
        b, c, t, d = speech_feature.size()
        speech_feature = self.au_conv_trans(
            speech_feature.transpose(1, 2).contiguous().view(b, t, c * d))
        speech_feature = self.speech_input_projection(speech_feature)
        keyword_feature = self.phn_emb(kw_label.to(torch.long))
        keyword_feature = self.keyword_input_projection(keyword_feature)

        speech_feature = self.speech_pe_module(speech_feature)
        keyword_feature = self.keyword_pe_module(keyword_feature)

        keyword_feature = self.forward_transformer(
            self.keyword_transformer, keyword_feature, attention_mask=kw_mask)

        speech_feature, (attention_scores, sph_emb_list) = self.forward_transformer(
            self.speech_transformer, speech_feature,
            attention_mask=sph_mask,
            cross_hidden_states=(keyword_feature, keyword_feature, cross_mask),
            analyse=True)

        additional_stats = {
            'keyword_label': kw_label,
            'keyword_len': kw_len,
            'speech_len': sph_len,
            'keyword_target': kws_target,
            'attention_maps': attention_scores,
        }

        ctc_alis = self.asr_phn_criterion.get_hyp(speech_feature)
        ctc_alis = ctc_alis.argmax(dim=-1)

        gts, alis = [], []
        for i in range(b):
            alis.append(ctc_alis[i][:sph_len[i]].tolist())
            gts.append(phn_label[i][:phn_len[i]].tolist())

        return gts, alis, kws_target.tolist(), additional_stats

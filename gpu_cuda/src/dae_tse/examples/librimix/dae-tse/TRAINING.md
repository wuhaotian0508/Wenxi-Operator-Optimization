# Restored training entry points

The public release contains inference code only. These two trainers restore a
compatible two-stage interface:

```bash
python wesep/bin/train_kce.py \
  --model_config exp/kce/model.yaml \
  --train_manifest data/kce/train.jsonl \
  --valid_manifest data/kce/valid.jsonl \
  --init_checkpoint exp/kce/epoch_149.pt \
  --exp_dir exp/kce_train

python wesep/bin/train_dae.py \
  --config exp/backbone/config.yaml \
  --train_manifest data/dae/train.jsonl \
  --init_checkpoint exp/backbone/models/checkpoint_150.pt \
  --exp_dir exp/dae_train
```

KCE manifest:

```json
{"wav":"/abs/a.wav","speaker":"spk001","phn_label":[[1,2],[19,38,7]]}
```

DAE manifest:

```json
{"mix":"/abs/mix.wav","target":"/abs/target.wav","keyword":[19,38,7]}
```

`phn_label` is a word-level phoneme-id list. The KCE trainer flattens it for
CTC and samples a consecutive keyword. The DAE trainer adds `psok=71` and
`peok=72`, as expected by the released inference path.

These are compatibility trainers, not a claim that the authors' private
training code has been recovered. Emilia still needs a converter that creates
these manifests and an online two-speaker mixture sampler.

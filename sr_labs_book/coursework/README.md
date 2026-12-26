# Coursework: Whisper speaker verification with a time-pool branch

Results of the experiments are collected in [REPORT.md](REPORT.md).

This folder trains an unfrozen Whisper-tiny speaker model on the VoxCeleb1 split used by lab 6, with one extra branch after the encoder.

Lab 6 trained on VoxCeleb1 dev speakers, not VoxCeleb2. The public Whisper tiny weights are the ASR pretrain. Coursework keeps that protocol: `iden_split` labels 1 and 2, test speakers from `vox1_meta.csv` excluded, and VoxCeleb1-O cleaned (`veri_test2.txt`) for EER.

Local VoxCeleb wav folders were removed. Audio is read from the shared tree through the maps in `data/lists/`.

## Data

- Train map: `data/lists/voxceleb1_train_to_mnt.txt`
- Validation map: `data/lists/voxceleb1_val_to_mnt.txt`
- O map: `data/lists/voxceleb1_o_to_mnt.txt`
- Shared wavs: `./VoxCeleb1Identification/wav`
- MUSAN chunks: `data/musan_split`
- RIRs: `./RIRS_NOISES/simulated_rirs`

## Model

The encoder is the lab 6 Whisper tiny encoder (`n_layer=-1`, `freeze_feats=False`). Its output `(B, 384, T)` goes through two branches:

- full branch: TDNN on the original time axis
- time-pool branch: average pool with stride 2, TDNN on `T/2`, nearest-neighbor upsample back to `T`

The branches are summed, then mean+std pooling and a maxout layer produce a 512-d embedding. Training uses AAM-Softmax, SGD, and OneCycle, matching lab 6.

### ReDimNet2 stage variants

`--variant` selects the model. The paper sections each idea comes from are noted in `model.py`; layers taken from the paper's reference implementation are in `paper_layers.py`.

| Variant | After the encoder | Experiment |
|---|---|---|
| `time_pool` | the two-branch model above | reference |
| `stage_full` | stem, then six stages at full time resolution. Each stage: weighted aggregation of all earlier maps, entry convolution, lab 6 TDNN block | 1a |
| `stage_pool` | the same, with the time stride of stages 3 to 6 set to 2, 2, 4, 4 (ReDimNet2 Table 1). Width 1194, so that MACs match `stage_full` | 1b |
| `paper_block` | `stage_pool` with the paper's 1D block (depthwise convolutions 7/19/31/59 plus one attention layer, hidden width 1/24 of the map width) and attentive statistics pooling | 2 |

Every stage output is upsampled to the encoder length before it is aggregated, so `stage_full` and `stage_pool` differ only in the time stride at which the blocks of stages 3 to 6 run. This mirrors the paper's comparison of ReDimNet2 against ReDimNet. The 2D half of a ReDimNet2 stage is left out because the encoder output has no frequency axis.

## Run

From the repository root, with the project virtualenv:

```bash
python -m coursework.train --epochs 40
python -m coursework.train --variant stage_pool --seed 42
python -m coursework.eval data/coursework_models/coursework_model_0039.pth
python -m coursework.eval_checkpoints
```

Checkpoints are written to `data/coursework_models/`, named `coursework_<variant>_s<seed>_model_<epoch>.pth` for runs started with a variant.

`eval_checkpoints` scores the saved lab 6 and coursework checkpoints on VoxCeleb1-O with both scorers (mean cosine, and the lab 6 score from `common.scoring`), measures validation accuracy on the full iden_split label-2 list, counts parameters and MACs, and writes a JSON summary to `data/eval_results/`.

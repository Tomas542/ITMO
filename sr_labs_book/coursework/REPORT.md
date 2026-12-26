# Coursework report: ReDimNet2 time pooling on the lab 6 Whisper speaker model

**Result.** The lab 6 baseline reaches 5.06% EER on VoxCeleb1-O cleaned. Adopting the ReDimNet2 stage structure after the Whisper encoder did not beat it: the best adopted model ties the baseline (5.03%) at 2.3 times the compute. Inside the adopted structure the paper's two ideas point the way the paper reports, but the effects are small. Time pooling with the width raised to match compute beats no time pooling (5.22% against 5.33%), and the paper's own 1D block with attentive pooling does better still for less compute (5.03%, 3.6 GMACs). Every coursework model was trained once, so differences below about 0.15 points are not established.

## 1. Setup shared by all experiments

- **Training data:** VoxCeleb1 dev, with the 40 test speakers removed. That gives 134,000 training and 14,642 validation utterances from 1,211 speakers (lab 6 split, `iden_split.txt` labels 1 and 2).
- **Augmentation:** MUSAN noise, music and speech, and RIR reverberation, applied on the fly to 80% of training segments, one type per segment.
- **Verification test:** VoxCeleb1-O cleaned (`veri_test2.txt`), 37,611 trials over 4,708 utterances of 40 unseen speakers.
- **Segments:** 4 seconds for training. A test utterance is scored as the mean cosine over 5 fixed 4-second chunks.
- **Metrics:** EER in percent, and closed-set accuracy over the full validation list. MACs are counted for the 4-second input of the embedder (convolution, linear and attention products).
- **Training recipe:** unchanged from lab 6 in every run: AAM-Softmax (margin 0.35, scale 32), SGD with momentum 0.9, learning rate 1e-4, no weight decay, OneCycle schedule, batch 128, 40 epochs.

## 2. Original lab 6

The lab is done in `lab6/lab6_blank.ipynb` in four steps.

1. **Data.** VoxCeleb1 dev and test sets, MUSAN and RIR are downloaded and unpacked. Training and validation lists are built from `iden_split.txt` (label 1 for training, label 2 for validation), leaving out the 40 speakers of the test set.
2. **Model.** A speaker embedder with the Whisper tiny encoder at the frame level, pretrained for speech recognition and unfrozen. Its blocks are listed in section 3.3.
3. **Training.** The recipe from section 1. Every 5 epochs the notebook computes the accuracy on the validation list and the EER on VoxCeleb1-O, and saves a checkpoint.
4. **Additional tasks.** Training without pretrained weights, with a frozen encoder, with other segment lengths, and with larger Whisper models.

Two training runs of this model exist. The run saved in the notebook reached 5.03% EER at epoch 34; the run whose checkpoint is on disk reached 5.16% at epoch 34 and 5.06% at epoch 39. The gap between them (0.14 points at the same epoch) is the run-to-run noise to keep in mind for everything below. Freezing the encoder (additional task 2) gives 18.5% EER, so all coursework runs keep it unfrozen.

## 3. Architectures

![Block diagram of the five architectures](images/architecture.png)

*Figure 1. The five architectures. The front-end at the top is identical in all of them. Parameter counts cover the embedder without the classification layer. The figure is drawn by `coursework/draw_architecture.py`.*

### 3.1 Short descriptions

| Architecture | After the Whisper encoder | Parameters after the encoder |
|---|---|---|
| A. Lab 6 baseline | one TDNN, statistics pooling, maxout segment layer | 3.54M |
| B. Time-pool side branch | a second branch (average pool by 2, TDNN, upsample) summed with the TDNN of A | 4.98M |
| C. 1a `stage_full` | stem, six stages at full time resolution, final weighted aggregation | 22.47M |
| D. 1b `stage_pool` | as C, with time pooling in stages 3 to 6 and width 1194 instead of 1024 | 41.45M |
| E. 2 `paper_block` | as D, with the paper's 1D subblock as the stage block and attentive statistics pooling | 25.82M |

### 3.2 Shared front-end

Identical in all five architectures; 5.86M parameters, all fine-tuned.

1. Instance normalisation of the waveform, then Whisper's log-mel: 80 bins, 25 ms window, 10 ms hop. A 4-second segment gives 80 × 401.
2. Whisper tiny encoder, first 3 of its 4 layers: conv1 (80→384, kernel 3) with GELU; conv2 (384→384, kernel 3, stride 2) with GELU, which gives 384 × 201; sinusoidal positional embedding; three residual attention blocks, each "LayerNorm, self-attention with 6 heads, add; LayerNorm, MLP 384→1536→384 with GELU, add"; a final LayerNorm.

The encoder output is 384 channels × 201 frames.

### 3.3 A. Lab 6 baseline

1. **Matching layer** (`TDNNSimple`): Conv1d 384→1024, kernel 1; ReLU; Conv1d 1024→1024, kernel 1. Output 1024 × 201. 1.44M parameters. Despite its name it is not a time-delay network: both kernels have size 1, so each output frame depends on one input frame only. It has no normalisation and no residual connection.
2. **Statistics pooling:** mean and standard deviation over time for each of the 1024 channels, giving a 2048-d vector. No parameters.
3. **Segment level** (`MaxoutSegmentLevel`): two independent Linear 2048→512, elementwise maximum, then BatchNorm without affine parameters. Output: the 512-d embedding. 2.10M parameters.

Nothing else follows the encoder.

### 3.4 B. Time-pool side branch

The first coursework model. Two branches run in parallel from the encoder output.

1. **Full branch:** the TDNN of A at 201 frames. Output 1024 × 201. 1.44M parameters.
2. **Time-pool branch:** AvgPool1d (kernel 2, stride 2), giving 384 × 100; the TDNN of A, giving 1024 × 100; nearest-neighbour interpolation back to 201 frames. 1.44M parameters.
3. **Sum** of the two branches with fixed equal weights. No parameters.
4. Statistics pooling (2048) and maxout segment layer (512-d), as in A.

Against A this only adds a second TDNN on a time-averaged copy of the encoder output. There are no learned aggregation weights and the width is unchanged, so compute rises by 9%.

### 3.5 C. 1a `stage_full`

The ReDimNet2 stage structure with the lab 6 block in every place. 201 frames throughout, map width W = 1024.

1. **Stem:** the lab 6 TDNN, 384→1024→1024. Output 1024 × 201, the first map. 1.44M parameters.
2. **Six stages.** Stage k, for k = 1 … 6:
   1. Weighted aggregation of all earlier maps (the stem output and the outputs of stages 1 to k−1). For each channel, a softmax over the maps, with equal weights at the start. Output 1024 × 201.
   2. Entry convolution: Conv1d 1024→1024, kernel 1, which equals the time stride. 1.05M parameters.
   3. Block: the lab 6 TDNN at constant width, Conv1d 1024→1024 kernel 1, ReLU, Conv1d 1024→1024 kernel 1. 2.10M parameters.
   4. No upsampling, because the stride is 1. The output becomes map k.
3. **Final weighted aggregation** of the seven maps (stem and six stages). Output 1024 × 201. The aggregation weights of all stages together take 0.03M parameters.
4. Statistics pooling (2048) and maxout segment layer (512-d), as in A.

Against A, the TDNN becomes the stem and six stages are inserted between it and the pooling. Each stage adds an entry convolution and a second TDNN.

### 3.6 D. 1b `stage_pool`

As C, with three changes: the width is 1194, stages 3 to 6 pool time, and the input is cropped to 200 frames.

1. **Crop:** 201 frames become 200, a multiple of the total time stride 4.
2. **Stem:** lab 6 TDNN 384→1194→1194. Output 1194 × 200. 1.89M parameters.
3. **Six stages** with time strides 1, 1, 2, 2, 4, 4:
   1. Weighted aggregation of all earlier maps. Every map is stored at 200 frames.
   2. Entry convolution, Conv1d 1194→1194, with kernel equal to the stride: stages 1–2 kernel 1, 200 frames (1.43M each); stages 3–4 kernel 2 and stride 2, 200 → 100 frames (2.85M each); stages 5–6 kernel 4 and stride 4, 200 → 50 frames (5.70M each).
   3. Block: lab 6 TDNN 1194→1194→1194, 2.85M parameters, running on 200, 200, 100, 100, 50, 50 frames.
   4. Nearest-neighbour upsampling to 200 frames: ×2 after stages 3–4, ×4 after stages 5–6.
4. **Final weighted aggregation.** Output 1194 × 200.
5. Statistics pooling, 2388-d; maxout segment layer 2388→512, 2.45M parameters.

The width 1194 was chosen so that this model costs the same MACs as C, 5.37 GMACs for a 4-second input. At width 1024 the time pooling saves 20% of the MACs, and the wider map uses up that saving.

### 3.7 E. 2 `paper_block`

Identical to D except for the stage block and the pooling.

**Stage block:** the paper's 1D subblock, 0.15M parameters per stage instead of 2.85M. Input and output have 1194 channels; the hidden width is 48, which is 1/24 of 1194 rounded to a multiple of the 4 attention heads.

1. Reduce: Conv1d 1194→48, kernel 1, then layer normalisation over the channels.
2. Four depthwise blocks with kernels 7, 19, 31 and 59: depthwise convolution (one filter per channel, same padding), BatchNorm, GELU, pointwise Conv1d 48→48, then add the block input. 2,832 parameters each.
3. One attention layer: self-attention with 4 heads of 12, add the input, LayerNorm; Linear 48→48, GELU (tanh approximation), Linear 48→48, add the input, LayerNorm. 14,304 parameters.
4. Expand: Conv1d 48→1194, kernel 1, then add the stage input.

**Pooling:** attentive statistics pooling with global context, 0.61M parameters. The map (1194 channels) is concatenated with its mean and standard deviation over time (3582 channels), passed through Conv1d kernel 1 → 128, tanh, and Conv1d kernel 1 → 1194, then a softmax over time. The output is the weighted mean and the weighted standard deviation of each channel, 2388-d.

Stem, entry convolutions, aggregation weights and segment level are the same as in D.

### 3.8 What changes from one experiment to the next

- **B against A:** adds a parallel branch (average pooling by 2, TDNN, nearest upsampling) and sums it with the TDNN of A. Nothing else changes.
- **C against A:** the TDNN becomes the stem. Six stages (weighted aggregation, 1×1 entry convolution, TDNN block at 1024) and a final weighted aggregation are inserted before the pooling.
- **D against C:** the width goes from 1024 to 1194. The entry convolutions of stages 3 to 6 become strided, with kernel 2, 2, 4, 4, so their blocks run on 100, 100, 50, 50 frames and their outputs are upsampled by 2 or 4. The input is cropped to 200 frames.
- **E against D:** the stage block is replaced by the paper's 1D subblock, and statistics pooling by attentive statistics pooling. Everything else is identical.

### 3.9 Where the parameters are

| Component | A | B | C | D | E |
|---|---|---|---|---|---|
| Whisper encoder | 5.86M | 5.86M | 5.86M | 5.86M | 5.86M |
| TDNNs before the stages (stem) | 1.44M | 2.89M | 1.44M | 1.89M | 1.89M |
| Entry convolutions of the 6 stages | – | – | 6.30M | 19.97M | 19.97M |
| Blocks of the 6 stages | – | – | 12.60M | 17.12M | 0.87M |
| Aggregation weights | – | – | 0.03M | 0.03M | 0.03M |
| Pooling | 0 | 0 | 0 | 0 | 0.61M |
| Maxout segment layer | 2.10M | 2.10M | 2.10M | 2.45M | 2.45M |
| **Total** | **9.40M** | **10.84M** | **28.32M** | **47.31M** | **31.68M** |

In D the entry convolutions are the largest part: the two kernel-4 convolutions of stages 5 and 6 alone hold 11.4M parameters.

## 4. Coursework experiments

### 4.1 What was adopted from ReDimNet2

| Paper idea | Source | How it was applied after the encoder |
|---|---|---|
| Pool time by 2 at intermediate stages, channels unchanged | §2.2, Table 1 | Time stride of stages 3 to 6 set to 2, 2, 4, 4 |
| Nearest-neighbour upsampling to the input length, only for aggregation | §2.2 | Every stage output is upsampled to the encoder length |
| Stage-wise weighted aggregation of all earlier stage outputs | §2.1 | Softmax weights per map and channel, equal at initialisation |
| Freed compute reallocated to channel width | §2.2 | Width raised from 1024 to 1194, which matches MACs to the unpooled model |
| 1D subblock: depthwise convolutions plus multi-head attention | §2.1 | Section 3.7 |
| Attentive statistics pooling | §2.1 | With global context, 128-d bottleneck |

The stage structure follows the paper's reference code. Each stage aggregates all earlier maps, applies an entry convolution whose kernel equals its time stride (1×1 when there is none), runs its block, and is upsampled again. The 2D half of a ReDimNet2 stage was left out because the encoder output has no frequency axis. Architecture B (section 3.4) is not from the paper: it was the first attempt, and it is kept as a reference.

### 4.2 EER at each validation epoch

| Epoch | Lab 6 baseline (notebook run) | B | C, 1a | D, 1b | E, 2 |
|---|---|---|---|---|---|
| 4 | 7.43 | – | 7.64 | 7.07 | 7.68 |
| 9 | 6.33 | – | 6.38 | 6.12 | 6.19 |
| 14 | 5.43 | – | 5.56 | 5.47 | 5.40 |
| 19 | 5.22 | – | 5.49 | 5.34 | 5.29 |
| 24 | 5.16 | – | 5.40 | 5.21 | 5.23 |
| 29 | 5.06 | – | 5.39 | 5.18 | 5.04 |
| 34 | 5.03 | 5.40 | 5.32 | 5.27 | 5.03 |
| 39 | – | – | 5.33 | 5.22 | 5.03 |

### 4.3 Final results

| Model | Epoch | Parameters | GMACs | EER | Val accuracy |
|---|---|---|---|---|---|
| A. Lab 6 baseline | 39 | 9.40M | 1.58 | 5.06% | 72.1% |
| B. Time-pool side branch | 34 | 10.84M | 1.72 | 5.40% | 72.3% |
| C. 1a `stage_full` | 39 | 28.32M | 5.37 | 5.33% | 72.4% |
| D. 1b `stage_pool` | 39 | 47.31M | 5.37 | 5.22% | 73.6% |
| E. 2 `paper_block` | 39 | 31.68M | 3.61 | 5.03% | 69.7% |

At epoch 34 the same ordering holds: 5.16, 5.40, 5.32, 5.27 and 5.03%. Each run took about 4 hours 10 minutes on one H100.

## 5. Conclusions

1. **The adopted structure does not beat the lab 6 baseline.** The best adopted model equals it (5.03% against 5.06%) with 2.3 times the MACs and 3.4 times the parameters.
2. **Both paper ideas help inside that structure.** At equal MACs, time pooling with a wider map beats no time pooling by 0.11 points. Replacing the lab 6 block with the paper's block and attentive pooling improves EER by a further 0.19 points and lowers compute by a third.
3. **The effects are small and unconfirmed.** They are of the same size as the gap between the two baseline runs. Several seeds per model would be needed before claiming them.
4. **Likely reason for the smaller gain (interpretation).** The paper trains from scratch on about five times more speakers and pools time inside both its 2D and 1D blocks. Here the pretrained encoder already supplies most of the information, and the stages mostly add parameters.

Not run: the paper's training recipe and its evaluation method with several seeds.

## 6. Reproduction

```bash
python -m coursework.train --variant stage_full --seed 42
python -m coursework.train --variant stage_pool --seed 42
python -m coursework.train --variant paper_block --seed 42
python -m coursework.eval_checkpoints
python -m coursework.draw_architecture
```

Training logs are in `data/train_logs/`, checkpoints in `data/coursework_models/`, and evaluation logs and JSON summaries in `data/eval_results/`. The layers taken from the paper's reference implementation are in `coursework/paper_layers.py`.

## Sources

- I. Yakovlev, A. Okhotnikov. ReDimNet2: Scaling Speaker Verification via Time-Pooled Dimension Reshaping. arXiv:2603.11841, 2026.
- Reference implementation: https://github.com/PalabraAI/redimnet2 (MIT license).
- Lab 6 of this repository: `lab6/lab6_blank.ipynb`, `lab6/exercises_blank.py`.

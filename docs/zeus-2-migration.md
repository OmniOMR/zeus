# Zeus 2 migration report

This page records how Zeus moved from TensorFlow to PyTorch and took in the MuSViT+Zeus model. It covers what changed, what was left out, how the port was checked, and what is still open. The user-facing summary is the [CHANGELOG](../CHANGELOG.md).


## Goals

- Drop TensorFlow and run on PyTorch.
- Train both the classic Zeus model and the MuSViT+Zeus model.
- Keep the CLI and the python API of Zeus 1 as they were, so that the documentation and the scripts written against them change as little as possible.


## What changed

**Two encoders, one decoder.** `ArchitectureOptions` gains `encoder`, which is `cnn` (the encoder Zeus has always had, in `grand24` and `solo26`) or `musvit` (the pre-trained MuSViT backbone, a projection and a bi-directional LSTM). The new preset `musvit26` is the MuSViT+Zeus architecture of the thesis: stave bands of 96×1024 pixels, `PRAIG/musvit`, an adapter of dimension 256 and a one-layer decoder. The architecture YAMLs of `grand24` and `solo26` only gain `encoder: "cnn"`, and a snapshot without the field reads as `cnn`.

**The network** lives in `src/zeus/model/network/`, a PyTorch reference implementation ported into Zeus. Its module and attribute names are the keys of the state dict a snapshot stores, so they are load-bearing.

**The `Zeus` class keeps its methods and their signatures**: `load`, `store`, `train`, `evaluate` and `predict`. The constructor and `Zeus.load` gain an optional `device`, and the constructor an `hf_token`. `materialize_weights` remains as a no-op.

**Snapshots** hold `weights.pt`, a state dict, instead of `weights.h5`. transformers 5 renamed the weights of its ViT, so the backbone is always stored under the transformers 4 names, and renamed to whatever the installed version uses when loaded (`network/vit_weight_names.py`). Without this, whether a snapshot loads would depend on the transformers version that wrote it.

**The token map** starts with `<bos> <eos> <pad> <unk>` instead of `<bos/eos> <unk>`.

**Preprocessing** is the reference implementation's, to the pixel. The `cnn` encoder reads grayscale images decoded and resized with OpenCV (`INTER_AREA`), with the height exact and the width capped as before. The `musvit` encoder reads RGB stave bands resized with PIL to the architecture's height and width.

**Augmentations** are a PyTorch port of the Zeus 1 filters, with the same `--augment` syntax.

**The training loop** keeps Zeus 1's log folder, snapshot, evaluation and early stopping behaviour. The mechanics are those of the reference implementation:

- Adam with epsilon 1e-7, fused on CUDA
- a cosine learning rate that changes once per epoch and ends at 1% of the initial rate
- gradients clipped to a norm of 1
- cross-entropy that ignores padding, with optional label smoothing
- the MuSViT backbone in a parameter group of its own, frozen until `--finetune-backbone-from`, then trained at `--backbone-learning-rate` with a linear warmup over `--backbone-warmup-epochs`

**New CLI options**:

- `zeus train`: `--label-smoothing`, `--finetune-backbone-from`, `--backbone-learning-rate`, `--backbone-warmup-epochs`, `--bf16`, `--hf-token`, `--workers` and `--device`.
- `zeus predict`, `zeus evaluate` and `zeus musibot`: `--device` and `--bf16`.
- `zeus musicorpus`: `--splits`.

`--quiet-tf` is still accepted and does nothing, so that old scripts keep running.

**Python** must be 3.11 or newer. OpenCV stays.


## Compatibility

**Zeus 1 snapshots do not load.** That covers every snapshot published so far. Nothing converts Keras weights. `Zeus.load` recognizes a Zeus 1 snapshot by `weights.h5`, `tags.txt`, `options.json` or a `<bos/eos>` token map, and raises `Zeus1SnapshotError`. The message says to install Zeus 1 (`v1.1.0`) in a python 3.10 virtual environment. The CLI prints it and exits with status 2.


## Deliberately left out

- **LoRA.** The backbone is fine-tuned through two methods only, `MusvitBackbone.set_trainable` and `trainable_parameters`, and that is where adapters would hook in.
- **Gradient checkpointing.**
- **Frozen, pre-extracted MuSViT features.**
- **The `raster` feature layout.**
- **The `aspect` option of the interpolated input**, and the `canvas` input.
- **Loading Zeus 1 snapshots.**


## How the port was checked

**The classic model.** A CNN model trained on Dolores by the reference implementation was loaded into Zeus 2 and recognized as `solo26`. On 27 test staves, its predictions were identical to the reference implementation's at batch sizes 1 and 8, and its teacher-forced logits differed by exactly 0.

**The MuSViT model.** No real trained MuSViT+Zeus model was available, and the real MuSViT weights are gated, so a fake one was built: a tiny random ViT, 96×1024 stave bands and the columns layout. It was saved in both the transformers 4 and transformers 5 weight naming. All 27 predictions matched the reference implementation's, and the stave bands and encoder outputs differed by exactly 0.

**Training.** Two runs checked the training loop:

- `solo26` for two epochs with every augmentation produced the usual log folder: tensorboard events, per-epoch snapshots, `final`, evaluation files and `training_options.yaml`.
- A MuSViT fine-tune with early stopping and the backbone unfrozen from epoch 2 produced a correct `ebest` snapshot and `early_stopping.yaml`. The backbone learning rate warmed up as configured, the backbone stayed unchanged in epoch 1, and its weights changed in epoch 2. The only exceptions were the attention key biases, whose gradient is zero by construction.

**The CLI.** `zeus evaluate` and `zeus predict --lmx` were run on the classic model's snapshot, and a fake Zeus 1 snapshot printed the downgrade message.

**The test suite** has 239 tests and runs in seconds on a CPU. It covers:

- the presets and the per-encoder checks of the architecture options
- the Zeus 1 refusal
- the transformers 4/5 weight naming, checked against the installed transformers
- the learning rate schedules
- batch padding
- snapshot round trips for both encoders
- one epoch of training
- `import zeus` and the CLI parser not importing torch

ruff and mypy pass.


## Not verified

- **Real MuSViT weights**, and a real trained MuSViT+Zeus model.
- **Training on a GPU cluster with Zeus 2.** The smoke tests ran on one machine. Whoever trains next should check that the device printed at the start of `zeus train` is the GPU.
- **[Training on the UFAL LRC cluster](training-on-lrc.md).** This page was updated without access to LRC: the python path is now given as `/opt/python/{version}`, and the `module load cuda` step was removed on the assumption that PyTorch's bundled CUDA libraries are enough. Someone who trains on LRC should confirm both. The author of this migration trains on AIC, whose setup this documentation does not describe and which may differ.
- **The CI workflow**, which now installs torch from PyTorch's CPU-only download index, has not run on GitHub yet.
- **The `v2.0.0` tag** that the install examples use does not exist until the release is cut.


## Differences from Zeus 1

**The `cnn` encoder does not train as Zeus 1 did.** Zeus 1 lowered the learning rate every step down to 0 and did not clip gradients. Zeus 2 trains it as it trains the `musvit` encoder, so the same `zeus train` command does not reproduce a Zeus 1 run. Restoring Zeus 1's schedule for `cnn` would be a small change in `model/schedule.py`. This is still open.

**Resized pixels differ from Zeus 1.** OpenCV's area interpolation replaces TensorFlow's resize, so a model sees slightly different pixels than under Zeus 1.

**There is no resuming.** Zeus 1 could not resume a training run, and Zeus 2 does not either. A long run such as the 300 epochs of the thesis recipe has to fit in one cluster job. This is recorded in [Rough edges](rough-edges.md).

**transformers is a hard dependency**, even for models that use only the `cnn` encoder.

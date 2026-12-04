# Model architecture

The Zeus model architecture is an encoder-decoder architecture. There are two encoders to choose from, `cnn` and `musvit`, in front of one and the same decoder.

The decoder auto-regressively produces the final output (sequence of LMX tokens), while looking at the whole encoder output through Bahdanau attention.


## The `cnn` encoder

The input image has a fixed height `H` and variable width `W`. The encoder uses convolutional layers (yellow) to reduce the spatial resolution of the image and extract features, and then bi-directional LSTM layers (red) contextualize the extracted representation. The encoder produces a sequence of 1D feature vectors, where the length of the sequence depends on the width `W` of the input image (it is reduced 16 times).

<img src="model-architecture.png" width="800"/>

The specific values (dimensions, features, layer counts) may be modified and they are specified by the `ArchitectureOptions` class. The ones in the diagram above correspond to the `grand24` architecture - the settings used to train the Zeus grand-staff model from 2024.


## The `musvit` encoder

The input image is resized to a stave band of a fixed height and a fixed width, whatever its aspect ratio, and read by [MuSViT](https://huggingface.co/PRAIG/musvit), a vision transformer pre-trained on pages of music, with its position embeddings interpolated to the band's size. The grid of 16×16 patches it produces becomes a sequence of one timestep per patch column, the rows of the column concatenated, which keeps the vertical position of every patch, and so the pitch. A projection and a bi-directional LSTM adapt that sequence to the decoder.

The backbone is frozen unless training is told to fine-tune it, see [Training Zeus](training-zeus.md#training-the-musvit-encoder). The MuSViT weights are gated on Hugging Face, so a new model needs the token of an account that accepted their terms. A snapshot holds all of the backbone's weights and loads without downloading anything.


## Pre-defined architectures

There are a few pre-defined architecture options you can choose from:

- `grand24` grand-staff architecture used in the [ICDAR 2024 paper](https://doi.org/10.1007/978-3-031-70552-6_4), `cnn` encoder, input image height is 192 pixels
- `solo26` solo-staff architecture introduced in 2026, `cnn` encoder, has reduced image height to 96 pixels
- `musvit26` the MuSViT+Zeus architecture introduced in 2026, `musvit` encoder starting from `PRAIG/musvit`, stave bands of 96×1024 pixels

When training a new model, the architecture to be used must be specified as part of the command:

```bash
zeus train ... --architecture solo26 ...
```

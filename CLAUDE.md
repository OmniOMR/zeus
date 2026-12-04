# Zeus

Zeus is a deep learning model for Optical Music Recognition (OMR): it reads an image of a staff or a grandstaff and produces the music notation on it, as LMX tokens and from those as MusicXML. The repository is a single python package that trains the model, stores and loads it as snapshots, and runs it for inference. See [README.md](README.md) and the [docs/](docs/) folder; the folder structure is documented in [docs/repository-layout.md](docs/repository-layout.md).

Zeus is also deployed as a *Model* inside [Musibot](https://github.com/OmniOMR/musibot), which runs it as a subprocess over a pipe protocol. Musibot's conventions are the ones this repository follows where the two overlap.


## Python version

This package requires **python 3.11** or newer and runs on PyTorch. Zeus 1 (up to `v1.1.0`) was a TensorFlow model pinned to python 3.10; Zeus 2 cannot load its snapshots and refuses them with a message saying to downgrade, see `model/zeus1_snapshot.py`. A Musibot *Worker Head* still runs Zeus in a virtual environment of its own, across a process boundary.


## Toolchain

The development environment is `.venv`, created with python 3.11 or newer and installed with `.venv/bin/pip install -e '.[dev]'`. Everything runs out of it:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m mypy
```

mypy is deliberately **not** `strict` here, unlike the Musibot components. This codebase descends from research code, and transformers and OpenCV are only partly typed, so strict mode would report hundreds of errors that say nothing about correctness. The configuration in `pyproject.toml` is the contract; tighten it as annotations arrive rather than adding `# type: ignore`.

Tests must not import torch unless they genuinely exercise it, and those that run a network use tiny ones on the CPU — the suite is expected to run in about ten seconds, which is what makes it worth running. `import zeus` and building the CLI parser must not import torch; tests guard both.


## Markdown conventions

Match the repository's existing markdown style when creating or editing `.md` files:

- Leave exactly one blank line after a heading.
- Leave exactly two blank lines before a heading (unless the heading is the first line of the file).
- Do not hard-wrap paragraphs — write each paragraph as a single line and let the editor soft-wrap it. Explicit wrapping leaves stray single words on their own lines in the author's editor.

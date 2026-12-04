"""Running Zeus as a Musibot *Model*.

[Musibot](https://github.com/OmniOMR/musibot) deploys OMR models as isolated
subprocesses. A *Worker Head* starts one, hands it two file descriptors, and
drives it with JSON lines; the images and transcriptions travel through a
directory. That is the whole of what Musibot asks, and it is what
`zeus musibot` implements.

The process boundary is the point. A model and the *Worker Head* driving it
share nothing but bytes, so each keeps the environment it needs — torch and its
GPU libraries on one side, `musibot-core` on the other — and neither constrains
the other's python version or dependencies.

Nothing in this package imports anything from Musibot: a *Model* speaks the
protocol and touches files, and carries no Musibot dependency at all.
"""

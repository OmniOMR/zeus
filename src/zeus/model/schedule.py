"""The learning rate schedules, as pure functions of the epoch.

Being functions of the epoch rather than state carried through the run, they
are trivially testable and say the same thing however the run got there.
"""

import math

from .training_options import TrainingOptions

COSINE_FLOOR = 0.01
"""Cosine decay ends at this fraction of the initial learning rate, not at 0."""


def learning_rate_at(epoch: int, options: TrainingOptions) -> float:
    """The learning rate of a (1-based) epoch.

    With `cos` decay it follows a cosine from the initial rate down towards
    1% of it over all the epochs, changing once per epoch.
    """
    if options.lr_decay == "none":
        return options.learning_rate
    if options.lr_decay != "cos":
        raise ValueError(f"Unknown decay '{options.lr_decay}'")
    assert options.epochs is not None, "Cosine decay needs a fixed number of epochs."
    floor = options.learning_rate * COSINE_FLOOR
    progress = (epoch - 1) / max(1, options.epochs)
    return floor + (options.learning_rate - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def trains_backbone(epoch: int, options: TrainingOptions) -> bool:
    """Whether the `musvit` backbone is trained in a (1-based) epoch."""
    return (
        options.backbone_finetuning_from is not None and epoch >= options.backbone_finetuning_from
    )


def backbone_learning_rate_at(epoch: int, options: TrainingOptions, progress: float = 1.0) -> float:
    """The learning rate of the `musvit` backbone after `progress` (0 to 1] of
    a (1-based) epoch.

    0 while the backbone is frozen. Then the backbone learning rate, scaled by
    the same schedule as the rest of the model so that it decays along with
    it, and during the warmup rising linearly from 0, step by step.
    """
    if not trains_backbone(epoch, options):
        return 0.0
    assert options.backbone_finetuning_from is not None
    rate = options.backbone_learning_rate * learning_rate_at(epoch, options) / options.learning_rate
    if options.backbone_warmup_epochs > 0:
        warmed = (
            epoch - options.backbone_finetuning_from + progress
        ) / options.backbone_warmup_epochs
        rate *= min(1.0, warmed)
    return rate

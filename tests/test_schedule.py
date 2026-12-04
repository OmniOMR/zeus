"""Tests for the learning rate schedules."""

import math

import pytest

from zeus.model.schedule import (
    COSINE_FLOOR,
    backbone_learning_rate_at,
    learning_rate_at,
    trains_backbone,
)
from zeus.model.training_options import TrainingOptions


def options(**overrides) -> TrainingOptions:
    values: dict = {
        "epochs": 10,
        "evaluation_from": 1,
        "evaluation_each": 1,
        "is_finetuning": False,
    }
    return TrainingOptions(**{**values, **overrides})


def test_cosine_decay_starts_at_the_learning_rate() -> None:
    assert learning_rate_at(1, options(learning_rate=1e-3)) == pytest.approx(1e-3)


def test_cosine_decay_is_halfway_down_at_half_time() -> None:
    rate = learning_rate_at(6, options(learning_rate=1e-3))

    assert rate == pytest.approx(1e-3 * (COSINE_FLOOR + 1) / 2)


def test_cosine_decay_never_reaches_zero() -> None:
    """It ends just above the floor, so the last epoch still learns."""
    last = learning_rate_at(10, options(learning_rate=1e-3))

    assert last > 1e-3 * COSINE_FLOOR
    assert last < learning_rate_at(9, options(learning_rate=1e-3))


def test_no_decay_is_constant() -> None:
    assert learning_rate_at(7, options(lr_decay="none")) == options().learning_rate


def test_the_backbone_is_frozen_unless_asked_for() -> None:
    assert not trains_backbone(10, options())
    assert backbone_learning_rate_at(10, options()) == 0.0


def test_the_backbone_is_frozen_until_its_first_epoch() -> None:
    late = options(backbone_finetuning_from=3, backbone_warmup_epochs=0)

    assert [trains_backbone(epoch, late) for epoch in (1, 2, 3, 4)] == [False, False, True, True]
    assert backbone_learning_rate_at(2, late) == 0.0


def test_the_backbone_warms_up_step_by_step() -> None:
    warming = options(backbone_finetuning_from=1, backbone_warmup_epochs=2, lr_decay="none")

    assert backbone_learning_rate_at(1, warming, progress=0.5) == pytest.approx(0.25e-5)
    assert backbone_learning_rate_at(2, warming, progress=1.0) == pytest.approx(1e-5)
    assert backbone_learning_rate_at(3, warming, progress=0.1) == pytest.approx(1e-5)


def test_the_backbone_decays_with_the_rest_of_the_model() -> None:
    decaying = options(backbone_finetuning_from=1, backbone_warmup_epochs=0)
    ratio = learning_rate_at(6, decaying) / decaying.learning_rate

    assert backbone_learning_rate_at(6, decaying) == pytest.approx(1e-5 * ratio)
    assert not math.isclose(ratio, 1.0)

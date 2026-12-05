# Copyright (c) 2017 The Verde Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
#
# This code is part of the Fatiando a Terra project (https://www.fatiando.org)
#
"""
Test the model selection code (cross-validation, etc).
"""
import warnings

import numpy as np
import numpy.testing as npt
import pytest
from sklearn.metrics import get_scorer

from verde import Trend, Vector, grid_coordinates, scatter_points
from verde.model_selection import BlockKFold, BlockShuffleSplit, cross_val_score


@pytest.fixture(name="trend")
def fixture_trend():
    "Coordinates and data for a 1-degree trend"
    coords = grid_coordinates((0, 10, -10, -5), spacing=0.1)
    coefs = (10, -1, 0.5)
    data = coefs[0] + coefs[1] * coords[0] + coefs[2] * coords[1]
    return coords, data, coefs


@pytest.mark.parametrize(
    "metric,expected",
    [(None, 1), ("r2", 1), (get_scorer("neg_mean_squared_error"), 0)],
    ids=["none", "R2", "MSE"],
)
def test_cross_val_score(trend, metric, expected):
    "Check that CV scores are perfect on a perfect model"
    coords, data = trend[:2]
    model = Trend(degree=1)
    scores = cross_val_score(model, coords, data, scoring=metric)
    npt.assert_allclose(scores, expected, atol=1e-10)


@pytest.mark.parametrize(
    "metric,expected",
    [(None, 1), ("r2", 1), (get_scorer("neg_mean_squared_error"), 0)],
    ids=["none", "R2", "MSE"],
)
def test_cross_val_score_vector(trend, metric, expected):
    "Check that CV works on Vector data types as well"
    coords, data = trend[:2]
    model = Vector([Trend(degree=1), Trend(degree=1)])
    scores = cross_val_score(model, coords, (data, data), scoring=metric)
    npt.assert_allclose(scores, expected, atol=1e-10)


def test_blockshufflesplit_fails_balancing():
    "Should raise an exception if balancing < 1."
    with pytest.raises(ValueError):
        BlockShuffleSplit(block_size=1, balancing=0)


@pytest.mark.parametrize("test_size", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.9])
def test_blockshufflesplit_balancing(test_size):
    "Make sure that the sets have the right number of points"
    coords = np.random.RandomState(seed=0).multivariate_normal(
        mean=[5, -7.5],
        cov=[[4, 0], [0, 9]],
        size=1000,
    )
    npoints = coords.shape[0]
    train_size = 1 - test_size
    cv = BlockShuffleSplit(
        block_size=1, random_state=0, test_size=test_size, balancing=20
    )
    for train, test in cv.split(coords):
        npt.assert_allclose(train.size / npoints, train_size, atol=0.01)
        npt.assert_allclose(test.size / npoints, test_size, atol=0.01)


def test_blockkfold_fails_n_splits_too_small():
    "Should raise an exception if n_splits < 2."
    BlockKFold(block_size=1, n_splits=2)
    with pytest.raises(ValueError):
        BlockKFold(block_size=1, n_splits=1)


def test_blockkfold_fails_n_splits_too_large():
    "Should raise an exception if n_splits < number of blocks."
    coords = grid_coordinates(region=(0, 3, -10, -7), shape=(4, 4))
    features = np.transpose([i.ravel() for i in coords])
    next(BlockKFold(block_shape=(2, 2), n_splits=4).split(features))
    with pytest.raises(ValueError) as error:
        next(BlockKFold(block_shape=(2, 2), n_splits=5).split(features))
    assert "Number of k-fold splits (5) cannot be greater" in str(error)


def test_blockkfold_cant_balance():
    "Should fall back to regular split if can't balance and print a warning"
    coords = scatter_points(region=(0, 3, -10, -7), size=10, random_state=2)
    features = np.transpose([i.ravel() for i in coords])
    cv = BlockKFold(block_shape=(4, 4), n_splits=8)
    with warnings.catch_warnings(record=True) as warn:
        splits = [i for _, i in cv.split(features)]
        assert len(warn) == 1
        assert issubclass(warn[-1].category, UserWarning)
        assert "Could not balance folds" in str(warn[-1].message)
    # Should revert to the unbalanced version
    cv_unbalanced = BlockKFold(block_shape=(4, 4), n_splits=8, balance=False)
    splits_unbalanced = [i for _, i in cv_unbalanced.split(features)]
    for balanced, unbalanced in zip(splits, splits_unbalanced):
        npt.assert_allclose(balanced, unbalanced)


@pytest.mark.parametrize("adjust", ["block_size", "region"])
def test_blockkfold_adjust(adjust):
    "BlockKFold should forward adjust to bordado.block_split"
    import bordado as bd

    coords = grid_coordinates(region=(0, 5, 0, 5), spacing=1)
    features = np.transpose([i.ravel() for i in coords])
    cv = BlockKFold(block_size=2, n_splits=2, balance=False, adjust=adjust)
    assert cv.adjust == adjust

    _, labels = bd.block_split(
        coordinates=(features[:, 0], features[:, 1]),
        block_size=2,
        adjust=adjust,
    )
    block_ids = np.unique(labels)
    splits = list(cv.split(features))
    assert len(splits) == 2
    # Every block must stay intact inside either train or test
    for _, test in splits:
        test_blocks = np.unique(labels[test])
        expected_test = np.where(np.isin(labels, test_blocks))[0]
        npt.assert_array_equal(test, expected_test)
    # All blocks are covered across folds
    covered = np.concatenate([test for _, test in splits])
    npt.assert_array_equal(np.sort(covered), np.arange(features.shape[0]))
    assert block_ids.size >= 2


def test_blockkfold_adjust_region_differs_from_block_size():
    "adjust='region' and adjust='block_size' produce distinct splits when non-divisible"
    coords = grid_coordinates(region=(0, 5, 0, 5), spacing=0.1)
    features = np.transpose([i.ravel() for i in coords])
    splits_bs = list(
        BlockKFold(
            block_size=1.8, n_splits=3, balance=False, adjust="block_size"
        ).split(features)
    )
    splits_reg = list(
        BlockKFold(block_size=1.8, n_splits=3, balance=False, adjust="region").split(
            features
        )
    )
    assert len(splits_bs) == 3
    assert len(splits_reg) == 3
    assert not all(
        np.array_equal(t1, t2) for (_, t1), (_, t2) in zip(splits_bs, splits_reg)
    )


def test_blockshufflesplit_adjust():
    "BlockShuffleSplit should forward adjust to bordado.block_split"
    coords = grid_coordinates(region=(0, 5, 0, 5), spacing=0.1)
    features = np.transpose([i.ravel() for i in coords])
    cv_bs = BlockShuffleSplit(
        block_size=1.8, n_splits=2, test_size=0.25, random_state=0, adjust="block_size"
    )
    cv_reg = BlockShuffleSplit(
        block_size=1.8, n_splits=2, test_size=0.25, random_state=0, adjust="region"
    )
    assert cv_bs.adjust == "block_size"
    assert cv_reg.adjust == "region"
    splits_bs = list(cv_bs.split(features))
    splits_reg = list(cv_reg.split(features))
    assert len(splits_bs) == 2
    assert len(splits_reg) == 2
    # Different block partitionings yield different test sets
    assert not all(
        np.array_equal(t1, t2) for (_, t1), (_, t2) in zip(splits_bs, splits_reg)
    )


@pytest.mark.parametrize("cv_cls", [BlockKFold, BlockShuffleSplit])
def test_block_cv_invalid_adjust(cv_cls):
    "Invalid adjust option should raise ValueError from bordado.block_split"
    coords = grid_coordinates(region=(0, 5, 0, 5), spacing=1)
    features = np.transpose([i.ravel() for i in coords])
    cv = cv_cls(block_size=2, n_splits=2, adjust="invalid")
    with pytest.raises(ValueError, match="adjust"):
        next(cv.split(features))

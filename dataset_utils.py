# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import tensorflow as tf


def balanced_round_robin(datasets):
    if not datasets:
        raise ValueError("balanced_round_robin requires at least one dataset")
    if any(dataset is None for dataset in datasets):
        raise ValueError("balanced_round_robin does not accept None datasets")
    choice = tf.data.Dataset.from_tensor_slices(
        tf.range(len(datasets), dtype=tf.int64)
    ).repeat()
    datasets = [dataset.repeat() for dataset in datasets]
    return tf.data.Dataset.choose_from_datasets(datasets, choice)

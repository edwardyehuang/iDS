# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import sys
import os

import numpy as np
import tensorflow as tf

import gc


def read_tesnor_ds_from_tfrecords_dir(
    example_mapping_fn, 
    input_dir, 
    input_prefix, 
    input_ext=".tfrecord", 
    compress=False,
    debug_mode=False,
):
    if not debug_mode:
        return read_tesnor_ds_from_tfrecords_dir_parallel(
            example_mapping_fn,
            input_dir,
            input_prefix,
            input_ext=input_ext,
            compress=compress,
        )

    matched_files = []

    for f in tf.io.gfile.listdir(input_dir):
        if input_prefix in f and input_ext in f:
            matched_files.append(os.path.join(input_dir, f))

    dataset = None

    compress = "ZLIB" if compress else None

    for path in matched_files:
        ds = tf.data.TFRecordDataset(path, compression_type=compress, num_parallel_reads=tf.data.experimental.AUTOTUNE)

        if debug_mode:
            debug_ds = ds.map(example_mapping_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)

            print(f"Checking tfrecord : {path}")

            checked_count = 0
            for _ in debug_ds:
                checked_count += 1

            print(f"Tfrecord : {path} checked {checked_count} examples : OK")

        if dataset is None:
            dataset = ds
        else:
            dataset = dataset.concatenate(ds)

    if dataset is not None:
        dataset = dataset.map(example_mapping_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)

    return dataset


def read_tesnor_ds_from_tfrecords_dir_interleave(
    example_mapping_fn,
    input_dir,
    input_prefix,
    input_ext=".tfrecord",
    compress=False,
    cycle_length=32,
    block_length=1,
    training=False,
):
    matched_files = []

    for f in tf.io.gfile.listdir(input_dir):
        if input_prefix in f and input_ext in f:
            matched_files.append(os.path.join(input_dir, f))

    matched_files = sorted(matched_files)

    compress = "ZLIB" if compress else None

    files_ds = tf.data.Dataset.from_tensor_slices(matched_files)

    if training:
        files_ds = files_ds.shuffle(len(matched_files), reshuffle_each_iteration=True)

    dataset = files_ds.interleave(
        lambda path: tf.data.TFRecordDataset(path, compression_type=compress),
        cycle_length=cycle_length,
        block_length=block_length,
        num_parallel_calls=tf.data.experimental.AUTOTUNE,
        deterministic=not training,
    )

    options = tf.data.Options()
    options.experimental_deterministic = not training

    dataset = dataset.with_options(options)
    dataset = dataset.map(example_mapping_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)

    return dataset


def read_tesnor_ds_from_tfrecords_dir_parallel(
    example_mapping_fn, 
    input_dir, 
    input_prefix, 
    input_ext=".tfrecord", 
    compress=False,
):
    matched_files = []

    for f in tf.io.gfile.listdir(input_dir):
        if input_prefix in f and input_ext in f:
            matched_files.append(os.path.join(input_dir, f))

    compress = "ZLIB" if compress else None

    dataset = tf.data.TFRecordDataset(matched_files, compression_type=compress, num_parallel_reads=tf.data.experimental.AUTOTUNE)

    ignore_order = tf.data.Options()
    ignore_order.experimental_deterministic = False

    if dataset is not None:
        dataset = dataset.with_options(ignore_order)
        dataset = dataset.map(example_mapping_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)

    return dataset


def save_tensor_ds_to_tfrecord(
    ds, 
    example_mapping_fn, 
    output_dir, 
    output_prefix, 
    output_ext=".tfrecord", 
    size_split=4e9, 
    compress=False,
    designated_index=-1,
):

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    count = 0
    bytes_count = 0
    split_count = 0

    # ds = ds.map(map_ds_to_example_string)

    output_path_with_prefix = os.path.join(output_dir, output_prefix)

    processed_list = []
    bytes_count = 0

    def save_tfrecord_to_path(data, path):
        __save_converted_string(data, path, compress=compress)

    for tensors in ds:

        converted_string = map_ds_to_example_string(tensors, example_mapping_fn)
        processed_list.append(converted_string)

        bytes_count += sys.getsizeof(converted_string.numpy())
        del converted_string

        count += 1
        print("Converted {}".format(count))

        if bytes_count >= size_split:

            if designated_index is None or designated_index == -1 or designated_index == split_count:
                path = "{}-{}{}".format(output_path_with_prefix, split_count, output_ext)
                save_tfrecord_to_path(processed_list, path)
            else:
                print("Skip saving tfrecord : {}-{}".format(output_path_with_prefix, split_count))

            split_count += 1
            processed_list.clear()
            del processed_list

            bytes_count = 0

            gc.collect()

            processed_list = []

    if processed_list:
        path = "{}-{}{}".format(output_path_with_prefix, split_count, output_ext)
        save_tfrecord_to_path(processed_list, path)


def __save_converted_string(processed_list, output_path, compress=False):
    ds = tf.data.Dataset.from_tensor_slices(processed_list)

    option = "ZLIB" if compress else None

    writer = tf.data.experimental.TFRecordWriter(output_path, option)
    writer.write(ds)
    # writer.close()


def map_ds_to_example_string(tensors, example_mapping_fn):
    example = tf.train.Example(features=tf.train.Features(feature=example_mapping_fn(*tensors)))
    example = example.SerializeToString()

    return tf.reshape(example, ())


def bytes_feature(tensor):
    data = tf.io.serialize_tensor(tensor)
    data = data.numpy()

    feature = tf.train.Feature(bytes_list=tf.train.BytesList(value=[data]))

    return feature


def int64_feature(value):
    """Returns an int64_list from a scalar Tensor, NumPy, or Python value."""
    if tf.is_tensor(value):
        value = value.numpy()
    value = np.asarray(value).item()
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))

# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import tensorflow as tf

import iseg.static_strings as ss
import ids.tfrecordutil as tfrecordutil

from ids.dataset import Dataset


# Label tensor layout: [..., 0] = semantic (contiguous class id, ignore_label for void),
#                      [..., 1] = instance (segment id, 0 for background).
# The instance channel is only valid where the semantic channel != ignore_label,
# since pad/erase augments fill every channel with ignore_label.
PANOPTIC_LABEL_CHANNELS = 2

# "semantic": return (image, semantic_label), compatible with existing semantic training.
# "panoptic": return (image, [H, W, 2] label) for panoptic/instance-aware models.
SEMANTIC_OUTPUT = "semantic"
PANOPTIC_OUTPUT = "panoptic"


class PanopticDataset(Dataset):
    def __init__(self, dataset_dir):

        super().__init__(dataset_dir)

        self.label_output_mode = SEMANTIC_OUTPUT

    def load_tensor_from_path(self, image_path, semantic_label_path, instance_label_path):

        image_data = tf.io.read_file(image_path)

        try:
            image_tensor = tf.image.decode_jpeg(
                image_data,
                channels=3,
                dct_method="INTEGER_ACCURATE",
                try_recover_truncated=True,
            )
        except:
            raise ValueError(f"Error: {image_path} is not a valid JPEG image.")

        image_tensor = tf.cast(image_tensor, tf.float32)

        semantic_label = tf.io.decode_png(tf.io.read_file(semantic_label_path), channels=1, dtype=tf.uint8)
        instance_label = tf.io.decode_png(tf.io.read_file(instance_label_path), channels=1, dtype=tf.uint16)

        semantic_label = tf.cast(semantic_label, tf.int32)
        instance_label = tf.cast(instance_label, tf.int32)

        label_tensor = tf.concat([semantic_label, instance_label], axis=-1)

        return image_tensor, label_tensor

    @tf.autograph.experimental.do_not_convert
    def _tfrecord_read_map_fn(self, example_proto):
        features = {
            ss.IMAGE: tf.io.FixedLenFeature([], tf.string, default_value=""),
            ss.LABEL: tf.io.FixedLenFeature([], tf.string, default_value=""),
            ss.HEIGHT: tf.io.FixedLenFeature([], tf.int64),
            ss.WIDTH: tf.io.FixedLenFeature([], tf.int64),
            ss.DEPTH: tf.io.FixedLenFeature([], tf.int64),
        }

        features = tf.io.parse_single_example(example_proto, features)

        image = self.tfrecord_decode_image(features[ss.IMAGE])
        label = tf.io.parse_tensor(features[ss.LABEL], tf.int32)

        image = tf.reshape(image, [features[ss.HEIGHT], features[ss.WIDTH], features[ss.DEPTH]])
        label = tf.reshape(label, [features[ss.HEIGHT], features[ss.WIDTH], PANOPTIC_LABEL_CHANNELS])

        return image, label

    def load_tf_data(self, training=False):

        train_ds, val_ds = super().load_tf_data(training=training)

        if self.label_output_mode == SEMANTIC_OUTPUT:
            if train_ds is not None:
                train_ds = train_ds.map(self._split_semantic_label_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)
            if val_ds is not None:
                val_ds = val_ds.map(self._split_semantic_label_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)

        return train_ds, val_ds

    def _split_semantic_label_fn(self, image, label):

        if label is None:
            return image, label

        semantic_label = label[..., 0]

        return image, semantic_label

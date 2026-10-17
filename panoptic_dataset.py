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

        # Thing/stuff class boundary for the panoptic label
        # canonicalization: subclasses that declare it (e.g. Coconut = 80)
        # get stuff regions merged into one segment per class (instance id
        # 0) at decode time — the canonical panoptic convention. None = no
        # canonicalization (raw instance channel, previous behavior).
        self.num_thing_classes = None

        # Panoptic copy-paste (off by default). Requires label_output_mode ==
        # PANOPTIC_OUTPUT; applied at dataset level on the raw decoded stream,
        # before the standard augment pipeline.
        self.panoptic_copy_paste = False
        self.panoptic_copy_paste_prob = 0.5
        # Donor decorrelation comes from the interleave reader itself (shard
        # order is shuffled per iterator with reshuffle_each_iteration=True),
        # so the record-level buffer only needs to be small; large values just
        # pin decoded full-resolution (image, label) tensors in host RAM.
        self.panoptic_copy_paste_shuffle_buffer = 256
        self.panoptic_copy_paste_num_thing_classes = 80
        # Donor jitter range multiplier (official deeplab2
        # panoptic_copy_paste_scale): the donor's scale range =
        # [min_scale_factor, max_scale_factor] x this, so pasted instances
        # are systematically smaller than host content.
        self.panoptic_copy_paste_donor_scale = 0.5

    def _canonicalize_stuff_instances(self, label_tensor):
        """Merge stuff regions into one segment per class (canonical panoptic).

        Args:
            label_tensor: An int32 [H, W, 2] label (channel 0 = class id,
                channel 1 = instance/segment id).

        Returns:
            An int32 [H, W, 2] label; unchanged when `num_thing_classes`
            is None. Otherwise stuff pixels (class >= num_thing_classes,
            which also covers void/ignore_label rows) get instance id 0,
            thing pixels keep their ids.
        """

        if self.num_thing_classes is None:
            return label_tensor

        class_map = label_tensor[..., 0]  # [H, W]
        instance_map = label_tensor[..., 1]  # [H, W]

        # Void rows (class == ignore_label) satisfy class >=
        # num_thing_classes, so they land on instance id 0 too — consistent
        # with the "instance channel is only valid where class != ignore"
        # convention above.
        is_stuff = class_map >= self.num_thing_classes  # [H, W]
        instance_map = tf.where(
            is_stuff, tf.zeros_like(instance_map), instance_map
        )  # [H, W]

        return tf.stack([class_map, instance_map], axis=-1)  # [H, W, 2]

    def process_tensor_ds(self, ds, is_training=False):

        # TODO: copy-paste currently hooks in at the dataset level (it needs a
        # donor sample, so it cannot be a per-sample augment in
        # AugmentationsPipeLine). Refactor it into the standard augment chain
        # once the pipeline supports paired samples.
        if is_training and ds is not None and self.panoptic_copy_paste:

            if self.label_output_mode != PANOPTIC_OUTPUT:
                raise ValueError(
                    "panoptic_copy_paste requires label_output_mode='panoptic' "
                    f"([H, W, 2] (class, instance id) labels), got '{self.label_output_mode}'"
                )

            from iseg.data_process.augments.panoptic_copy_paste import apply_panoptic_copy_paste_to_dataset

            ds = apply_panoptic_copy_paste_to_dataset(
                ds,
                prob=self.panoptic_copy_paste_prob,
                num_thing_classes=self.panoptic_copy_paste_num_thing_classes,
                ignore_label=self.ignore_label,
                shuffle_buffer_size=self.panoptic_copy_paste_shuffle_buffer,
                donor_scale_min=self.min_scale_factor * self.panoptic_copy_paste_donor_scale,
                donor_scale_max=self.max_scale_factor * self.panoptic_copy_paste_donor_scale,
            )

        return super().process_tensor_ds(ds, is_training)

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
        label_tensor = self._canonicalize_stuff_instances(label_tensor)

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
        label = self._canonicalize_stuff_instances(label)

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

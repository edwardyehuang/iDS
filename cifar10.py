# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import os

from functools import partial

import numpy as np
import tensorflow as tf

from ids.dataset import TFRECOD_PNG
from ids.imagenet1k import ImageNet1K
from iseg.data_process.augments import RandomFlipImageAugment
from iseg.data_process.augments.lambda_augment import LambdaAugment
from iseg.data_process.pipeline import ClassificationAugmentationsPipeLine


IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32
IMAGE_DEPTH = 3

NUM_TEST_IMAGES = 10000

# Each record is 1 label byte followed by 3072 image bytes (1024 red, 1024 green, 1024 blue).
RECORD_BYTES = 1 + IMAGE_HEIGHT * IMAGE_WIDTH * IMAGE_DEPTH

TRAIN_BATCH_FILES = [
    "data_batch_1.bin",
    "data_batch_2.bin",
    "data_batch_3.bin",
    "data_batch_4.bin",
    "data_batch_5.bin",
]

TEST_BATCH_FILE = "test_batch.bin"


class Cifar10(ImageNet1K):
    """CIFAR-10 dataset (binary version).

    Reuses the ImageNet1K classification recipe machinery (augment knobs,
    mixup/cutmix configuration, tfrecord format). The training augment can
    switch between the classic CIFAR-10 recipe (pad + random crop + flip)
    and the ImageNet-style heavy augment pipeline.
    """

    def __init__(self, dataset_dir):
        super().__init__(dataset_dir)

        self.num_class = 10
        self.ignore_label = 11
        self.val_image_count = NUM_TEST_IMAGES

        self.crop_height = IMAGE_HEIGHT
        self.crop_width = IMAGE_WIDTH
        self.eval_crop_height = IMAGE_HEIGHT
        self.eval_crop_width = IMAGE_WIDTH
        self.eval_crop_pct = 1.0

        # CIFAR-10 images are tiny; keep tfrecord storage lossless.
        self.tfrecord_image_encoded_type = TFRECOD_PNG

        # Classic CIFAR-10 recipe: zero-pad 4 pixels on each side, random crop
        # back to 32x32, then random horizontal flip. Set to False to use the
        # ImageNet-style heavy augment pipeline instead.
        self.use_classic_cifar_augment = True
        self.cifar_random_crop_padding = 4

    def load_trainval_tensor_ds(self):

        print(f"Loading CIFAR-10 binary data from {self.dataset_dir}")

        train_images, train_labels = self._load_batch_files(
            [os.path.join(self.dataset_dir, x) for x in TRAIN_BATCH_FILES]
        )
        val_images, val_labels = self._load_batch_files(
            [os.path.join(self.dataset_dir, TEST_BATCH_FILE)]
        )

        if self.shuffle_raw_image_paths:
            shuffled_indices = np.random.permutation(len(train_images))
            train_images = train_images[shuffled_indices]
            train_labels = train_labels[shuffled_indices]

        train_ds = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
        val_ds = tf.data.Dataset.from_tensor_slices((val_images, val_labels))

        train_ds = train_ds.map(self._cast_tensors_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)
        val_ds = val_ds.map(self._cast_tensors_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)

        return train_ds, val_ds

    @staticmethod
    def _cast_tensors_fn(image, label):
        return tf.cast(image, tf.float32), tf.cast(label, tf.int32)

    def _load_batch_files(self, file_paths):

        images_list = []
        labels_list = []

        for file_path in file_paths:

            if not os.path.exists(file_path):
                raise ValueError(f"CIFAR-10 batch file does not exist: {file_path}")

            raw = np.fromfile(file_path, dtype=np.uint8)

            if raw.size % RECORD_BYTES != 0:
                raise ValueError(f"CIFAR-10 batch file {file_path} has invalid size {raw.size}")

            raw = raw.reshape(-1, RECORD_BYTES)

            labels = raw[:, 0].astype(np.int32)

            # CHW (1024R + 1024G + 1024B) -> HWC
            images = raw[:, 1:].reshape(-1, IMAGE_DEPTH, IMAGE_HEIGHT, IMAGE_WIDTH)
            images = np.transpose(images, (0, 2, 3, 1))

            images_list.append(images)
            labels_list.append(labels)

        images = np.concatenate(images_list, axis=0)
        labels = np.concatenate(labels_list, axis=0)

        return images, labels

    def create_augment_pipeline(self, training=False):

        if not self.use_classic_cifar_augment:
            return super().create_augment_pipeline(training=training)

        target_h = self.crop_height
        target_w = self.crop_width

        if not training:
            target_h = self.eval_crop_height if self.eval_crop_height is not None else self.crop_height
            target_w = self.eval_crop_width if self.eval_crop_width is not None else self.crop_width

        augments = []

        if training:
            if self.cifar_random_crop_padding > 0:
                augments.append(LambdaAugment(
                    partial(
                        random_crop_with_padding,
                        target_height=target_h,
                        target_width=target_w,
                        padding=self.cifar_random_crop_padding,
                    ),
                    name="random_crop_with_padding",
                ))

            augments.append(RandomFlipImageAugment(self.prob_of_flip))

        pipeline_name = "cifar10_train_pipeline" if training else "cifar10_eval_pipeline"

        return ClassificationAugmentationsPipeLine(
            target_height=target_h,
            target_width=target_w,
            augments=augments,
            name=pipeline_name,
        )


def random_crop_with_padding(image, label, target_height, target_width, padding):

    image = tf.image.resize_with_crop_or_pad(
        image,
        target_height + 2 * padding,
        target_width + 2 * padding,
    )

    image = tf.image.random_crop(image, [target_height, target_width, IMAGE_DEPTH])

    return image, label

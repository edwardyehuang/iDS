# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import os
import tensorflow as tf
import numpy as np

from PIL import Image

INAGE_DIR = "images"
LABEL_DIR = "labels"

SEGMENTATION_TRAIN_FILENAME = "train.txt"
SEGMENTATION_EVAL_FILENAME = "val.txt"

IMAGE_FILE_EXTENSION = ".jpg"
LABEL_FILE_EXTENSION = ".png"

from .dataset import Dataset
from .voc2012 import get_colormap

from iseg.data_process.augments.random_flip_augment import RandomFlipAugment, RandomFlipWithLabelSwapAugment

CLASSES_FILENAME = "classes.txt"


class PascalParts(Dataset):
    """PASCAL-Part dataset with 193 global part classes + background (0).

    Numbered part instances (e.g. wheel_1..wheel_10) are merged into a single
    part class, following the merge suggestion in the official part2ind.m.
    See tools/convert_pascal_parts.py and classes.txt in the dataset dir.

    Like VOC2012, background (0) is a real, well-defined class (pixels outside
    every object silhouette), not an "unlabeled" marker as in Pascal Context.
    It is therefore trained and evaluated as a normal class by default, which
    matches the common practice of part segmentation benchmarks (e.g.
    Pascal-Part-58/108/201, where background is included as a class).

    Many part classes are left/right specific (e.g. person.llleg vs
    person.rlleg), so horizontal flip augmentation additionally swaps the
    label ids of mirrored part pairs (see create_augment_pipeline).
    """

    def __init__(self, dataset_dir, background_to_ignore_label=False):

        super().__init__(dataset_dir)

        self.ignore_label = 255
        self.num_class = 194
        self.val_image_count = 5105
        self.compress = True
        self.random_jepg_quality = False

        if background_to_ignore_label:
            self.num_class = 193
            self.ignore_label = 0

        self.__label_color_map = self.create_label_colormap()

    def load_data_paths(self, dataset_dir):

        image_dir = os.path.join(dataset_dir, INAGE_DIR)
        label_dir = os.path.join(dataset_dir, LABEL_DIR)

        train_list_path = os.path.join(dataset_dir, SEGMENTATION_TRAIN_FILENAME)
        val_list_path = os.path.join(dataset_dir, SEGMENTATION_EVAL_FILENAME)

        return (
            self.__get_data_paths(train_list_path, image_dir, label_dir),
            self.__get_data_paths(val_list_path, image_dir, label_dir),
        )

    def __get_data_paths(self, names_list_path, images_dir, labels_dir):

        with open(names_list_path, "r") as f:
            images_names = f.read().split()

        images_paths = [os.path.join(images_dir, image_name + IMAGE_FILE_EXTENSION) for image_name in images_names]
        labels_paths = [os.path.join(labels_dir, image_name + LABEL_FILE_EXTENSION) for image_name in images_names]

        return images_paths, labels_paths

    def create_label_colormap(self):
        return get_colormap()

    def create_augment_pipeline(self, training=False):

        pipeline = super().create_augment_pipeline(training=training)

        if not training:
            return pipeline

        swap_table = self.__build_flip_swap_table()

        for i, augment in enumerate(pipeline.augments):
            if isinstance(augment, RandomFlipAugment):
                pipeline.augments[i] = RandomFlipWithLabelSwapAugment(
                    prob_of_flip=augment.prob_of_flip,
                    swap_table=swap_table,
                )

        return pipeline

    def __build_flip_swap_table(self):
        """Build a 256-entry lookup table that maps each part label id to the
        id of its horizontally mirrored counterpart (e.g. left leg <-> right
        leg). Ids without a mirrored counterpart map to themselves.

        Pairs are derived from the part names in classes.txt: a part whose
        name contains "left"/starts with "l" (left side) is paired with the
        corresponding "right"/"r" part of the same class, if it exists.
        """

        swap_table = list(range(256))

        classes_path = os.path.join(self.dataset_dir, CLASSES_FILENAME)

        if not os.path.isfile(classes_path):
            print(f"Warning: {classes_path} not found, flip will not swap left/right part labels")
            return swap_table

        with open(classes_path, "r") as f:
            id_to_name = {}
            for line in f:
                line = line.strip()
                if not line:
                    continue
                gid, name = line.split(maxsplit=1)
                id_to_name[int(gid)] = name

        class_to_names = {}
        for gid, name in id_to_name.items():
            if gid == 0:  # background
                continue
            class_name, part_name = name.split(".", maxsplit=1)
            class_to_names.setdefault(class_name, {})[part_name] = gid

        for class_name, parts in class_to_names.items():
            for part_name, gid in parts.items():
                if "left" in part_name:
                    mirror_name = part_name.replace("left", "right")
                elif part_name.startswith("l"):
                    mirror_name = "r" + part_name[1:]
                else:
                    continue

                if mirror_name in parts:
                    mirror_gid = parts[mirror_name]
                    swap_table[gid] = mirror_gid
                    swap_table[mirror_gid] = gid

        return swap_table

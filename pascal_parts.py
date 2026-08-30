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

# Left/right mirrored part pairs as global label ids, in sync with
# tools/convert_pascal_parts.py (and the generated classes.txt).
# Used to swap label ids under horizontal flip augmentation.
FLIP_SWAP_PAIRS = [
    (3, 4),        # aeroplane.lwing <-> aeroplane.rwing
    (15, 16),      # bird.leye <-> bird.reye
    (20, 21),      # bird.lwing <-> bird.rwing
    (22, 24),      # bird.lleg <-> bird.rleg
    (23, 25),      # bird.lfoot <-> bird.rfoot
    (30, 31),      # bus.leftside <-> bus.rightside
    (34, 35),      # bus.leftmirror <-> bus.rightmirror
    (43, 44),      # car.leftside <-> car.rightside
    (47, 48),      # car.leftmirror <-> car.rightmirror
    (56, 57),      # cat.leye <-> cat.reye
    (58, 59),      # cat.lear <-> cat.rear
    (63, 65),      # cat.lfleg <-> cat.rfleg
    (64, 66),      # cat.lfpa <-> cat.rfpa
    (67, 69),      # cat.lbleg <-> cat.rbleg
    (68, 70),      # cat.lbpa <-> cat.rbpa
    (73, 74),      # cow.leye <-> cow.reye
    (75, 76),      # cow.lear <-> cow.rear
    (78, 79),      # cow.lhorn <-> cow.rhorn
    (82, 84),      # cow.lfuleg <-> cow.rfuleg
    (83, 85),      # cow.lflleg <-> cow.rflleg
    (86, 88),      # cow.lbuleg <-> cow.rbuleg
    (87, 89),      # cow.lblleg <-> cow.rblleg
    (92, 93),      # dog.leye <-> dog.reye
    (94, 95),      # dog.lear <-> dog.rear
    (99, 101),     # dog.lfleg <-> dog.rfleg
    (100, 102),    # dog.lfpa <-> dog.rfpa
    (103, 105),    # dog.lbleg <-> dog.rbleg
    (104, 106),    # dog.lbpa <-> dog.rbpa
    (110, 111),    # horse.leye <-> horse.reye
    (112, 113),    # horse.lear <-> horse.rear
    (117, 119),    # horse.lfuleg <-> horse.rfuleg
    (118, 120),    # horse.lflleg <-> horse.rflleg
    (121, 123),    # horse.lbuleg <-> horse.rbuleg
    (122, 124),    # horse.lblleg <-> horse.rblleg
    (126, 127),    # horse.lfho <-> horse.rfho
    (128, 129),    # horse.lbho <-> horse.rbho
    (136, 137),    # person.leye <-> person.reye
    (138, 139),    # person.lear <-> person.rear
    (140, 141),    # person.lebrow <-> person.rebrow
    (147, 150),    # person.llarm <-> person.rlarm
    (148, 151),    # person.luarm <-> person.ruarm
    (149, 152),    # person.lhand <-> person.rhand
    (153, 156),    # person.llleg <-> person.rlleg
    (154, 157),    # person.luleg <-> person.ruleg
    (155, 158),    # person.lfoot <-> person.rfoot
    (162, 163),    # sheep.leye <-> sheep.reye
    (164, 165),    # sheep.lear <-> sheep.rear
    (167, 168),    # sheep.lhorn <-> sheep.rhorn
    (171, 173),    # sheep.lfuleg <-> sheep.rfuleg
    (172, 174),    # sheep.lflleg <-> sheep.rflleg
    (175, 177),    # sheep.lbuleg <-> sheep.rbuleg
    (176, 178),    # sheep.lblleg <-> sheep.rblleg
    (182, 183),    # train.hleftside <-> train.hrightside
    (189, 190),    # train.cleftside <-> train.crightside
]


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

        The pairs are hardcoded (FLIP_SWAP_PAIRS) so this class is
        self-contained; they must stay in sync with tools/convert_pascal_parts.py
        (and the generated classes.txt).
        """

        swap_table = list(range(256))

        for gid, mirror_gid in FLIP_SWAP_PAIRS:
            swap_table[gid] = mirror_gid
            swap_table[mirror_gid] = gid

        return swap_table

# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import os
import random

from .panoptic_dataset import PanopticDataset


IMAGE_DIR = "images"
EVAL_IMAGE_DIR = "images"

TRAIN_SEMANTIC_DIR = "labels"
TRAIN_INSTANCE_DIR = "labels_instance"
EVAL_SEMANTIC_DIR = "labels"
EVAL_INSTANCE_DIR = "labels_instance"

TRAIN_FILENAME = "train.txt"
EVAL_FILENAME = "val.txt"

# COCONut-L subset2 (Objects365 patches 32/35/40) images were renamed to
# (v2_number + 300000).jpg while their masks kept objects365_v2_*.png names.
# This tsv (shipped under panoptic/) maps the objects365 name to the image name.
OBJECT365_IMAGE_NAME_MAP = os.path.join("panoptic", "objects365_image_name_mapping.tsv")

IMAGE_FILE_EXTENSION = ".jpg"
LABEL_FILE_EXTENSION = ".png"

# 133 = 80 thing (0-79) + 53 stuff (80-132), contiguous, following detectron2 convention
NUM_CLASS = 133
VAL_IMAGE_COUNT = 25617


class Coconut(PanopticDataset):
    def __init__(self, dataset_dir):

        super().__init__(dataset_dir)

        self.ignore_label = 255
        self.num_class = NUM_CLASS
        self.val_image_count = VAL_IMAGE_COUNT
        self.compress = True

        # Thing/stuff boundary (see the NUM_CLASS comment above): stuff
        # regions are canonicalized to one segment per class at decode time.
        self.num_thing_classes = 80

        self.__image_name_map = None


    def load_data_paths(self, dataset_dir):

        train_list_path = os.path.join(dataset_dir, TRAIN_FILENAME)
        val_list_path = os.path.join(dataset_dir, EVAL_FILENAME)

        return (
            self.__get_data_paths(
                train_list_path,
                os.path.join(dataset_dir, IMAGE_DIR),
                os.path.join(dataset_dir, TRAIN_SEMANTIC_DIR),
                os.path.join(dataset_dir, TRAIN_INSTANCE_DIR),
            ),
            self.__get_data_paths(
                val_list_path,
                os.path.join(dataset_dir, EVAL_IMAGE_DIR),
                os.path.join(dataset_dir, EVAL_SEMANTIC_DIR),
                os.path.join(dataset_dir, EVAL_INSTANCE_DIR),
            ),
        )

    def __get_data_paths(self, names_list_path, images_dir, semantic_dir, instance_dir):

        with open(names_list_path, "r") as f:
            images_names = f.read().split()

        if self.shuffle_raw_image_paths:
            random.shuffle(images_names)

        image_name_map = self.__load_image_name_map()

        images_paths = [
            os.path.join(images_dir, image_name_map.get(name, name) + IMAGE_FILE_EXTENSION)
            for name in images_names
        ]
        semantic_paths = [os.path.join(semantic_dir, name + LABEL_FILE_EXTENSION) for name in images_names]
        instance_paths = [os.path.join(instance_dir, name + LABEL_FILE_EXTENSION) for name in images_names]

        return images_paths, semantic_paths, instance_paths

    def __load_image_name_map(self):

        if self.__image_name_map is not None:
            return self.__image_name_map

        self.__image_name_map = {}

        map_path = os.path.join(self.dataset_dir, OBJECT365_IMAGE_NAME_MAP)
        if os.path.exists(map_path):
            with open(map_path, "r") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) == 2:
                        src_stem = os.path.splitext(parts[0])[0]
                        dst_stem = os.path.splitext(parts[1])[0]
                        self.__image_name_map[src_stem] = dst_stem

        return self.__image_name_map

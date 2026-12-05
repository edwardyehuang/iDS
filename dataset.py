# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import iseg.static_strings as ss
import tensorflow as tf

import ids.tfrecordutil as tfrecordutil

from iseg.data_process.pipeline import StandardAugmentationsPipeline
from iseg.utils.data_loader import load_image_tensor_from_path


TFRECOD_PNG = "png"
TFRECOD_JPEG = "jpeg"


class Dataset(object):
    @property
    def dataset_dir(self):
        return self.__dataset_dir

    def __init__(self, dataset_dir):
        self.__dataset_dir = dataset_dir

        self.mean_pixel = [127.5, 127.5, 127.5]

        self.ignore_label = 255
        self.num_class = 21
        self.val_image_count = 0
        self.class_weights=None

        self.crop_height = 512
        self.crop_width = 512

        self.eval_crop_height = None
        self.eval_crop_width = None

        self.prob_of_flip = 0.5
        self.min_scale_factor = 0.5
        self.max_scale_factor = 2.0
        self.scale_factor_step_size = 0.25

        self.max_resize_height = None
        self.max_resize_width = None

        self.random_brightness = True
        self.photo_metric_distortion = False
        self.random_erase = True
        self.random_jepg_quality = False

        # Label-aware RandAugment for segmentation (off by default).
        self.seg_rand_augment = False
        self.seg_rand_augment_num_layers = 2
        self.seg_rand_augment_magnitude = 9.0

        self.swap_trainval = False

        self.compress = True
        self.trainval = False
        self.batch_balance = False

        self.shuffle_raw_image_paths = False

        self.random_noisy_eval_level = 0.0

        # tfrecord options
        self.use_tfrecord = True
        self._force_use_raw_image = False
        self.tfrecord_debug_mode = False
        self.tfrecord_image_encoded = True
        self.tfrecord_image_encoded_type = TFRECOD_JPEG
        self.tfrecord_jepg_quality = 100
        self.tfrecord_jepg_chroma_downsampling = False

        self.tfrecord_use_interleave = True
        self.tfrecord_interleave_cycle_length = 32

        self.apply_cache = False

        self.__train_augments_pipeline = None
        self.__val_augments_pipeline = None


    def load_data_paths(self, dataset_dir):
        raise RuntimeError("You shoud not call the base class")


    def load_tf_data(self, training=False):

        train_ds = None
        val_ds = None

        if not self.use_tfrecord or self._force_use_raw_image:
            train_ds, val_ds = self.load_trainval_tensor_ds()
        else:
            if not isinstance(self.__dataset_dir, str):
                raise ValueError('Path of TFRecord must be "str", not "{}"'.format(type(self.__dataset_dir)))

            train_ds = self.read_tf_record(True)
            val_ds = self.read_tf_record(False)

        if self.swap_trainval:
            tmp = train_ds
            train_ds = val_ds
            val_ds = tmp

        if self.trainval and val_ds is not None:
            train_ds = train_ds.concatenate(val_ds)

        if self.apply_cache:

            if train_ds is not None and training:
                train_ds = train_ds.cache()
                print("Applied train_ds cache")

            if val_ds is not None and not training:
                val_ds = val_ds.cache()
                print("Applied val_ds cache")

        train_ds = self.process_tensor_ds(train_ds, True)
        val_ds = self.process_tensor_ds(val_ds, False)

        return train_ds, val_ds


    def read_tf_record(self, training=False):
        input_prefix = ss.TRAIN if training else ss.VAL

        if self.tfrecord_use_interleave and not self.tfrecord_debug_mode:
            return tfrecordutil.read_tesnor_ds_from_tfrecords_dir_interleave(
                self._tfrecord_read_map_fn,
                self.__dataset_dir,
                input_prefix,
                compress=self.compress,
                cycle_length=self.tfrecord_interleave_cycle_length,
                training=training,
            )

        return tfrecordutil.read_tesnor_ds_from_tfrecords_dir(
            self._tfrecord_read_map_fn, 
            self.__dataset_dir, 
            input_prefix, 
            compress=self.compress,
            debug_mode=self.tfrecord_debug_mode,
        )


    def save_tf_record(self, output_dir, compress=False, size_split=8e9, designated_index=-1):

        train_ds, val_ds = self.load_trainval_tensor_ds()

        if train_ds is not None:
            tfrecordutil.save_tensor_ds_to_tfrecord(
                example_mapping_fn=self._tfrecord_write_map_fn,
                ds=train_ds,
                output_dir=output_dir,
                output_prefix=ss.TRAIN,
                compress=compress,
                size_split=size_split,
                designated_index=designated_index,
            )

        if val_ds is not None:
            tfrecordutil.save_tensor_ds_to_tfrecord(
                example_mapping_fn=self._tfrecord_write_map_fn,
                ds=val_ds,
                output_dir=output_dir,
                output_prefix=ss.VAL,
                compress=compress,
                size_split=size_split,
                designated_index=designated_index,
            )


    def tfrecord_decode_image(self, image_feature):

        if not self.tfrecord_image_encoded:
            return image_feature

        image = tf.io.parse_tensor(image_feature, tf.string)

        if self.tfrecord_image_encoded_type == TFRECOD_PNG:
            image = tf.io.decode_png(image)
        elif self.tfrecord_image_encoded_type == TFRECOD_JPEG:
            image = tf.io.decode_jpeg(image, dct_method="INTEGER_ACCURATE", try_recover_truncated=True)
        else:
            image = tf.io.decode_image(image)

        image = tf.cast(image, tf.float32)
        
        return image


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
        label = tf.reshape(label, [features[ss.HEIGHT], features[ss.WIDTH], 1])

        return image, label
    

    def tfrecord_encode_image(self, image_tensor):

        if self.tfrecord_image_encoded:
            image_tensor = tf.cast(image_tensor, tf.uint8)

            if self.tfrecord_image_encoded_type == TFRECOD_PNG:
                image_tensor = tf.io.encode_png(image_tensor, compression=9)
            elif self.tfrecord_image_encoded_type == TFRECOD_JPEG:
                image_tensor = tf.io.encode_jpeg(
                    image_tensor, 
                    format="rgb", 
                    quality=self.tfrecord_jepg_quality, 
                    chroma_downsampling=self.tfrecord_jepg_chroma_downsampling,
                    optimize_size=True,
                )
            else:
                raise ValueError(f"Unknown image encoded type: {self.tfrecord_image_encoded_type}")

        return image_tensor


    @tf.autograph.experimental.do_not_convert
    def _tfrecord_write_map_fn(self, image_tensor, label_tensor):
        image_shape = tf.shape(image_tensor).numpy().tolist()

        features = dict()

        image_tensor = self.tfrecord_encode_image(image_tensor)

        features[ss.IMAGE] = tfrecordutil.bytes_feature(image_tensor)
        features[ss.HEIGHT] = tfrecordutil.int64_feature(image_shape[0])
        features[ss.WIDTH] = tfrecordutil.int64_feature(image_shape[1])
        features[ss.DEPTH] = tfrecordutil.int64_feature(image_shape[2])

        if label_tensor is not None:
            features[ss.LABEL] = tfrecordutil.bytes_feature(label_tensor)

        return features


    def load_trainval_tensor_ds(self):

        print(f"Loading raw image from {self.__dataset_dir}")

        training_paths, val_paths = self.load_data_paths(self.__dataset_dir)

        train_ds = val_ds = None

        if training_paths is not None:
            train_ds = self.load_tensor_ds_from_path(training_paths)

        if val_paths is not None:
            val_ds = self.load_tensor_ds_from_path(val_paths)

        return train_ds, val_ds


    def load_tensor_ds_from_path(self, paths):
        path_dataset = tf.data.Dataset.from_tensor_slices(tuple(paths))
        return path_dataset.map(self.load_tensor_from_path, num_parallel_calls=tf.data.experimental.AUTOTUNE)


    def load_tensor_from_path(self, image_path, label_path):

        return load_image_tensor_from_path(image_path, label_path)


    def process_tensor_ds(self, ds, is_training=False):

        if is_training:
            if not self.__train_augments_pipeline:
                self.__train_augments_pipeline = self.create_augment_pipeline(True)

            return self.__train_augments_pipeline(ds)
        else:
            if not self.__val_augments_pipeline:
                self.__val_augments_pipeline = self.create_augment_pipeline(False)

            return self.__val_augments_pipeline(ds)


    def create_augment_pipeline(self, training=False):

        return StandardAugmentationsPipeline(
            training=training,
            mean_pixel=self.mean_pixel,
            ignore_label=self.ignore_label,
            max_resize_height=self.max_resize_height,
            max_resize_width=self.max_resize_width,
            crop_height=self.crop_height,
            crop_width=self.crop_width,
            eval_crop_height=self.eval_crop_height,
            eval_crop_width=self.eval_crop_width,
            prob_of_flip=self.prob_of_flip,
            min_scale_factor=self.min_scale_factor,
            max_scale_factor=self.max_scale_factor,
            scale_factor_step_size=self.scale_factor_step_size,
            random_brightness=self.random_brightness,
            photo_metric_distortions=self.photo_metric_distortion,
            seg_rand_augment=self.seg_rand_augment,
            seg_rand_augment_num_layers=self.seg_rand_augment_num_layers,
            seg_rand_augment_magnitude=self.seg_rand_augment_magnitude,
            random_erase=self.random_erase,
            random_noisy_eval_level=self.random_noisy_eval_level,
        )


    def configure_model(self, distribute_strategy, model):
        """Hook for datasets to configure model-specific training settings."""
        pass

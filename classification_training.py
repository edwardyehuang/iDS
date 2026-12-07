# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassificationLossConfig:
    from_logits: bool
    from_soft_label: bool
    label_smoothing: float


@dataclass(frozen=True)
class ClassificationTrainingAdapter:
    num_class: int
    mixup_alpha: float
    mixup_prob: float
    cutmix_alpha: float
    cutmix_prob: float
    mix_switch_prob: float
    batch_label_smoothing: float
    loss_config: ClassificationLossConfig

    def create_post_batch_augment(self, num_class=None):
        from iseg.data_process.augments.classification_batch_mix_augment import ClassificationBatchMixAugment

        if num_class is None:
            num_class = self.num_class

        return ClassificationBatchMixAugment(
            num_class=int(num_class),
            mixup_alpha=self.mixup_alpha,
            mixup_prob=self.mixup_prob,
            cutmix_alpha=self.cutmix_alpha,
            cutmix_prob=self.cutmix_prob,
            switch_prob=self.mix_switch_prob,
            label_smoothing=self.batch_label_smoothing,
        )

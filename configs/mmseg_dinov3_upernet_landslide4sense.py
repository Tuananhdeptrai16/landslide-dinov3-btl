"""
Reference MMSegmentation-style configuration for Landslide4Sense-2022 + DINOv3 + UPerNet.

Note:
- On Google Colab / Kaggle, `scripts/train.py` uses pure PyTorch + `timm` so it runs
  reliably in <30s without `mmcv` CUDA compilation issues.
- If you have an environment with `open-mmlab/mmsegmentation` + `mmcv` installed,
  this config documents the exact equivalent Encoder-Decoder specification
  (14-band Landslide4Sense -> ResidualSpectralAdapter -> DINOv3 ViT-S/16 -> UPerHead).
"""

# Dataset settings
dataset_type = "Landslide4SenseDataset"
data_root = "data/landslide4sense"
crop_size = (256, 256)

# Model specification (MMSegmentation EncoderDecoder convention)
model = dict(
    type="EncoderDecoder",
    data_preprocessor=dict(
        type="SegDataPreProcessor",
        size=crop_size,
        pad_val=0,
        seg_pad_val=255,
    ),
    backbone=dict(
        type="DINOv3MultiBandBackbone",
        timm_model_name="vit_small_patch16_dinov3.lvd1689m",
        in_channels=14,
        img_size=256,
        out_indices=(2, 5, 8, 11),
        freeze_backbone=False,
        pretrained=True,
    ),
    decode_head=dict(
        type="UPerHead",
        in_channels=[384, 384, 384, 384],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 4),
        channels=256,
        dropout_ratio=0.1,
        num_classes=2,
        align_corners=False,
        loss_decode=[
            dict(type="DiceLoss", use_sigmoid=False, loss_weight=0.5),
            dict(type="FocalLoss", use_sigmoid=True, gamma=2.0, alpha=0.75, loss_weight=0.5),
        ],
    ),
)

# Optimizer & Schedule
optim_wrapper = dict(
    type="AmpOptimWrapper",
    optimizer=dict(type="AdamW", lr=3e-4, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={"backbone": dict(lr_mult=0.1)}),
    clip_grad=dict(max_norm=1.0),
)

param_scheduler = [
    dict(type="LinearLR", start_factor=0.1, by_epoch=True, begin=0, end=3),
    dict(type="CosineAnnealingLR", T_max=37, by_epoch=True, begin=3, end=40),
]

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=40, val_interval=1)
val_evaluator = dict(type="IoUMetric", iou_metrics=["mIoU", "mFscore"])

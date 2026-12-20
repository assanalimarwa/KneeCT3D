import inspect

import torch
from monai.networks.nets import UNETR, SwinUNETR

from .config import NUM_CLASSES, ROI_SIZE


def build_model(arch="swinunetr", roi_size=ROI_SIZE, feature_size=48, checkpointing=True):
    """ViT-based 3D segmentation networks.

    swinunetr: Swin Transformer (hierarchical ViT) encoder + CNN decoder. Best on small datasets.
    unetr:     plain ViT encoder (16^3 patches, 12 layers) + CNN decoder.
    """
    if arch == "swinunetr":
        kwargs = dict(in_channels=1, out_channels=NUM_CLASSES, feature_size=feature_size,
                      use_checkpoint=checkpointing, spatial_dims=3)
        if "img_size" in inspect.signature(SwinUNETR.__init__).parameters:
            kwargs["img_size"] = roi_size  # older MONAI versions require it
        return SwinUNETR(**kwargs)
    if arch == "unetr":
        return UNETR(in_channels=1, out_channels=NUM_CLASSES, img_size=roi_size,
                     feature_size=16, hidden_size=768, mlp_dim=3072, num_heads=12,
                     proj_type="conv", norm_name="instance", res_block=True)
    raise ValueError(f"Unknown arch {arch}")


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["arch"], tuple(cfg["roi_size"]), cfg.get("feature_size", 48),
                        checkpointing=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg

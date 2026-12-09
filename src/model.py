"""U-Net (ResNet34 encoder), loading checkpoints, and the CE + Dice loss."""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from src.classes import IGNORE, LOVEDA_SHARE, NUM_CLASSES


def build_model(pretrained=True):
    """pretrained=True downloads ImageNet weights for the encoder (only needed for training from scratch)."""
    return smp.Unet(encoder_name="resnet34",
                    encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=NUM_CLASSES)


def load_model(path, device):
    model = build_model(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:   # in case we later save {model, optimizer, ...}
        state = state["model"]
    model.load_state_dict(state)
    # channels_last: same results, ~1.6x faster on CPU (and the usual layout for fp16 on GPU)
    return model.to(device, memory_format=torch.channels_last).eval()


def class_weights(share=LOVEDA_SHARE):
    freq = torch.tensor(share, dtype=torch.float32) / 100
    w = 1 / torch.sqrt(freq)
    return w / w.mean()


def make_loss(device, weights=None):
    weights = class_weights() if weights is None else weights
    ce = nn.CrossEntropyLoss(weight=weights.to(device), ignore_index=IGNORE)
    dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE)
    return lambda logits, masks: ce(logits, masks) + dice(logits, masks)

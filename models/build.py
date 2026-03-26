# models/build.py
import torch.nn as nn
from torchvision import models

def build_model(cfg):
    model_name = cfg["model_name"]
    num_classes = cfg["num_classes"]

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if cfg.get("pretrained", True) else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(2048, num_classes)

    elif model_name == "stage1_macro":
        from models.stage1_model import Stage1Macro
        model = Stage1Macro(num_classes=num_classes)

    elif model_name == "stage2_depthwise":
        from models.stage2_model import Stage2Depthwise
        model = Stage2Depthwise(num_classes=num_classes)

    elif model_name == "stage3_inverted":
        from models.stage3_model import Stage3Inverted
        model = Stage3Inverted(num_classes=num_classes)

    elif model_name == "stage4_micro":
        from models.stage4_model import Stage4Micro
        model = Stage4Micro(num_classes=num_classes)

    elif model_name == "stage5_convnext":
        from models.stage5_model import Stage5ConvNeXt
        model = Stage5ConvNeXt(num_classes=num_classes)

    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    return model
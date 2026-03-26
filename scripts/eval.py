import argparse
import yaml
import torch

from models.build import build_model
from utils.dataloader import dataloader
from utils.metrics import compute_flops, accuracy
from utils.imagenet_labels import load_class_mapping


def load_config(base_path, stage_path):
    with open(base_path) as f:
        base = yaml.safe_load(f)
    with open(stage_path) as f:
        stage = yaml.safe_load(f)
    base.update(stage)
    return base


@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()
    total_correct, total_samples = 0, 0

    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_correct += accuracy(outputs, labels)
        total_samples += images.size(0)

    return 100 * total_correct / total_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=str, required=True)
    parser.add_argument("--stage", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=False, default=None)
    args = parser.parse_args()

    config = load_config(args.base, args.stage)
    device = torch.device(config["device"])

    # 모델 빌드
    model = build_model(config)
    model = model.to(device)

    # checkpoint 로드
    if args.ckpt:
        print(f"loading checkpoint: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"checkpoint stage: {ckpt.get('stage')}, epoch: {ckpt.get('epoch')}")
    else:
        print(f"no checkpoint, using pretrained weights")

    compute_flops(model, config["img_size"], config["device"])

    _, val_loader, class_to_idx = dataloader(config)

    idx_to_name = load_class_mapping(class_to_idx, config)

    # 평가
    val_acc = evaluate(model, val_loader, device)
    print(f"\nStage {config['stage']} Val Acc: {val_acc:.2f}%")


if __name__ == "__main__":
    main()
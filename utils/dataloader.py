import torch
from torchvision.transforms import v2
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import transforms, datasets
import random

def train_transforms(config):
    img_size = config['img_size']
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25),
    ])

def val_transforms(config):
    img_size=config['img_size']
    return transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

class CollateFn:
    def __init__(self, num_classes):
        self.cutmix = v2.CutMix(num_classes=num_classes)
        self.mixup = v2.MixUp(num_classes=num_classes)
        self.cutmix_or_mixup = v2.RandomChoice([self.cutmix, self.mixup])
    def __call__(self, batch):
        collated = torch.utils.data.default_collate(batch)
        if random.random() < 0.5:
            return self.cutmix_or_mixup(*collated)
        return collated


def build_collate_fn(config):
    return CollateFn(num_classes=config['num_classes'])

def dataloader(config):
    # val.X를 먼저 로드해 100개 전체 클래스의 공통 class_to_idx 확보
    val_dataset = datasets.ImageFolder(
        root=f"{config['data_root']}/val.X",
        transform=val_transforms(config)
    )
    common_class_to_idx = val_dataset.class_to_idx

    # train.X1~4 각각 25개 클래스 → 공통 매핑으로 레이블 재지정
    train_datasets = []
    for i in range(1, 5):
        ds = datasets.ImageFolder(
            root=f"{config['data_root']}/train.X{i}",
            transform=train_transforms(config)
        )
        ds.samples = [(path, common_class_to_idx[ds.classes[old_idx]])
                      for path, old_idx in ds.samples]
        ds.targets = [s[1] for s in ds.samples]
        ds.class_to_idx = common_class_to_idx
        train_datasets.append(ds)

    train_dataset = ConcatDataset(train_datasets)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        collate_fn=build_collate_fn(config)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
    )

    return train_loader, val_loader, common_class_to_idx
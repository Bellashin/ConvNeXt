import os
import yaml
import torch
import random
import argparse
import numpy as np

from models.build import build_model
from utils.dataloader import dataloader
from utils.trainer import Trainer
from utils.metrics import compute_flops
from utils.imagenet_labels import load_class_mapping

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(base_path, stage_path):
    with open(base_path) as f:
        base = yaml.safe_load(f)
    with open(stage_path) as f:
        stage = yaml.safe_load(f)
    base.update(stage)
    return base

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=str, required=True)
    parser.add_argument("--stage", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.base, args.stage)

    set_seed(config['seed'])

    model = build_model(config)
    model = model.to(config['device'])
    flops, params = compute_flops(model, config['img_size'], config['device'])

    train_loader, val_loader, class_to_idx = dataloader(config)
    idx_to_name = load_class_mapping(class_to_idx, config)
    print(f'{len(idx_to_name)}개 클래스 로드 완료')

    if config.get('use_wandb'):
        from utils.logger import Logger
        logger = Logger(config)
        logger.update_config({
            'flops_G': flops /1e9,
            'params_G': params/1e6
        })

    trainer = Trainer(model, train_loader, val_loader, config)
    trainer.fit()

if __name__ == '__main__':
    main()

'''
Mixed Precision(AMP) 
- fp16과 fp32가 다루는 숫자 범위가 다른 만큼 속도 차이도 난다
- 둘의 이점을 사용하여 학습을 수행하는 방법이다
'''
import os
import math
import time
import torch
import wandb
import torch.nn as nn
from tqdm import tqdm
from torch.amp import GradScaler, autocast
from utils.metrics import accuracy
from utils.logger import Logger

class Trainer:
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        self.device = torch.device(config['device'])
        self.model = self.model.float().to(self.device)

        self.use_amp = config.get("use_amp", False)
        self.scaler = GradScaler(device=config['device']) if self.use_amp else None

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.1))

        self.best_acc = 0.0
        self.start_epochs =0
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
        }
        
        # EMA
        if config.get('resume'):
            self._load_checkpoint(config['resume'])
        self.ema_decay = config.get('ema_decay', 0.9999)
        self.ema_shadow = {}
        self.ema_backup = {}
        self._init_ema()

        self.save_dir = os.path.join(config['save_dir'], f"stage{config['stage']}")
        os.makedirs(self.save_dir, exist_ok=True)

        self.logger = Logger(config)

# 옵티마이저/스케쥴러 ===============================================
    def _build_optimizer(self):
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )
    
    #이해하기
    def _build_scheduler(self):
        total_epochs = self.config['epochs']
        warmup_epochs = self.config['warmup_epochs']

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch+1) / max(1, warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            return 0.5*(1.0 + math.cos(math.pi*progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

# EMA ===============================================
#이해하기
    def _init_ema(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.ema_shadow[name] = param.data.clone()

    def _update_ema(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.ema_shadow[name] = (
                    self.ema_decay*self.ema_shadow[name] + (1.0 - self.ema_decay)*param.data
                )

    def _apply_ema(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.ema_backup[name] = param.data.clone()
                param.data = self.ema_shadow[name]
    
    def _restore_ema(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.ema_backup[name]
        self.ema_backup = {}


# 체크 포인트 ===============================================
    def _load_checkpoint(self, checkpoint_path):
        print(f'loading checkpoint')
        checkpoint = torch.load(checkpoint_path, map_location = self.device)

        # 전 스테이지에서 구조가 바뀐 레이어는 건너뛰지만 구조가 바뀌지 않은 레이어는 가중치를 가져온다
        model_state = self.model.state_dict()
        pretrained_state = checkpoint['model_state_dict']

        matched = {
            k: v for k, v in pretrained_state.items()
            if k in model_state and v.shape == model_state[k].shape
        }
        skipped = [k for k in pretrained_state if k not in matched]

        model_state.update(matched)
        self.model.load_state_dict(model_state)

        print(f'loaded {len(matched)} layer, skipped {len(skipped)}')
        if skipped:
            print(f'skipped - {skipped}')

        # 같은 stage에서의 학습일 재개할 때만 optimizer, scheduler, ema, epochs 복원
        if checkpoint.get('stage') == self.config['stage']:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if self.use_amp and checkpoint.get('scaler_state_dict'):
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if checkpoint.get('ema_shadow'):
                self.ema_shadow = checkpoint['ema_shadow']
            self.start_epochs = checkpoint['epoch'] +1
            self.best_acc = checkpoint['best_accuracy']
            self.history = checkpoint.get('history', self.history)
            print(f'resuming from epoch {self.start_epochs}')
        
    def _save_checkpoint(self, epoch, is_best =False):
        checkpoint ={
            'epoch': epoch,
            'stage': self.config['stage'],
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.use_amp else None,
            'ema_shadow': self.ema_shadow,
            'best_accuracy': self.best_acc,
            'history': self.history,
            'config': self.config
        }
        torch.save(checkpoint, os.path.join(self.save_dir, 'last_checkpoint.pth'))

        if is_best:
            torch.save(checkpoint, os.path.join(self.save_dir, 'best_checkpoint.pth'))

# 학습 / 검증 ===============================================
    def _train_one_epoch(self, epoch):
        self.model.train()
        total_loss, total_correct, total_samples = 0.0, 0.0, 0.0
        start = time.time()

        for step, (images, labels) in enumerate(self.train_loader):
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast(device_type = 'mps'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            self._update_ema()

            total_loss += loss.item()*images.size(0)
            total_correct += accuracy(outputs, labels)
            total_samples += images.size(0)

            if (step+1)%self.config['log_interval']==0:
                print(
                    f"Epoch [{epoch+1}/{self.config['epochs']}] "
                    f"Step [{step+1}/{len(self.train_loader)}] "
                    f"Loss: {total_loss/total_samples:.4f} "
                    f"Acc: {100*total_correct/total_samples:.2f}% "
                    f"LR: {self.scheduler.get_last_lr()[0]:.6f} "
                    f"Time: {time.time()-start:.1f}s"
                )
        return total_loss/total_samples, 100*total_correct/total_samples
    
    @torch.no_grad()
    def _validate(self):
        self._apply_ema()
        self.model.eval()

        total_loss, total_correct, total_samples = 0.0, 0.0, 0.0

        for images, labels in self.val_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            if self.use_amp:
                with autocast(device_type ='mps'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()*images.size(0)
            total_correct += accuracy(outputs, labels)
            total_samples += images.size(0)

        self._restore_ema()

        return total_loss/total_samples, 100*total_correct/total_samples
    
    
    def fit(self):
        print(f"stage {self.config['stage']} 학습 시작 "
              f"(epoch {self.start_epochs} → {self.config['epochs']})\n")
        
        for epoch in range(self.start_epochs, self.config['epochs']):
            train_loss, train_acc = self._train_one_epoch(epoch)
            val_loss, val_acc = self._validate()
            self.scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            is_best = val_acc > self.best_acc
            if is_best:
                self.best_acc = val_acc
            
            self._save_checkpoint(epoch, is_best)

            print(
                f"\n[Epoch {epoch+1}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                f"Best: {self.best_acc:.2f}%\n"
            )

            self.logger.log({
                "epoch": epoch + 1,
                "train/loss": train_loss,
                "train/acc": train_acc,
                "val/loss": val_loss,
                "val/acc": val_acc,
                "lr": self.scheduler.get_last_lr()[0]
            })
        self.logger.finish()
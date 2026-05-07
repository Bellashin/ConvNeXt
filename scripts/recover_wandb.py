import torch
import wandb

RUN_ID = "ld0c1oyz"
CHECKPOINT_PATH = "results/stage1/last_checkpoint.pth"

checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
history = checkpoint["history"]
config = checkpoint["config"]

# wandb 웹에서 마지막으로 기록된 epoch 확인 후 조정 (0-indexed)
start_epoch = 23

wandb.init(
    project="ConVneXt_study",
    id=RUN_ID,
    resume="must",
    config=config,
)

for epoch in range(start_epoch, len(history["train_loss"])):
    wandb.log({
        "epoch": epoch + 1,
        "train/loss": history["train_loss"][epoch],
        "train/acc": history["train_acc"][epoch],
        "val/loss": history["val_loss"][epoch],
        "val/acc": history["val_acc"][epoch],
    })
    print(f"Epoch {epoch+1} logged")

wandb.finish()
print("Done.")

import torch
from thop import profile

def accuracy(outputs, labels):
    pred = outputs.argmax(dim=1)
    if labels.dim() >1:
        labels = labels.argmax(dim=1)
    return (pred == labels).sum().item()

def compute_flops(model, img_size, device):
    model.eval()
    dummy_input = torch.randn(1, 3, img_size, img_size).to(device)

    flops, params = profile(model, inputs=(dummy_input,), verbose=False)

    print(f'FLOPs : {flops / 1e9:.2f} G')

    return flops, params

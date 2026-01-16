# -*- coding: utf-8 -*-
import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import random

# --- Import existing modules ---
import config
from dataset import CornDiseaseDataset, collate_fn_skip_errors
from model import get_model

# ==============================================================================
# Helper Classes: Label Smoothing, Mixup
# ==============================================================================

class LabelSmoothingLoss(nn.Module):
    """
    Implementation of Label Smoothing Loss
    """
    def __init__(self, classes, smoothing=0.1, dim=-1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.dim = dim

    def forward(self, pred, target):
        pred = pred.log_softmax(dim=self.dim)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))

def mixup_data(x, y, alpha=1.0, use_cuda=True):
    """
    Mixup data augmentation
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def seed_everything(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

# ==============================================================================
# Transform Generation
# ==============================================================================

def get_transforms(is_augmix=False):
    """
    Returns transforms based on AugMix flag
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if is_augmix:
        # Baseline + AugMix strategy
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.AugMix(),  # Strong augmentation
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        # Baseline (Standard) strategy
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

def get_val_transform():
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

# ==============================================================================
# Training Core
# ==============================================================================

def train_ablation_epoch(model, loader, criterion, optimizer, device, config_name):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    use_mixup = 'Mixup' in config_name
    
    for i, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        if use_mixup:
            # Mixup logic
            inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, alpha=0.2) 
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            
            # Simple acc calculation for mixup
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (lam * predicted.eq(targets_a.data).cpu().sum().float()
                        + (1 - lam) * predicted.eq(targets_b.data).cpu().sum().float())
        else:
            # Standard logic
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

# ==============================================================================
# Experiment Runner
# ==============================================================================

def run_experiment(ablation_type, device):
    print(f"\n{'='*60}")
    print(f">> Running Ablation: {ablation_type}")
    print(f"{'='*60}")
    
    # 1. Prepare Model
    model = get_model('caformer', num_classes=config.NUM_CLASSES, pretrained=True)
    model = model.to(device)
    
    # 2. Prepare Loss
    if 'LabelSmoothing' in ablation_type:
        print("   [Info] Loss: Label Smoothing (eps=0.1)")
        criterion = LabelSmoothingLoss(classes=config.NUM_CLASSES, smoothing=0.1)
    else:
        print("   [Info] Loss: Standard Cross Entropy")
        criterion = nn.CrossEntropyLoss()
        
    # 3. Prepare Transforms
    if 'AugMix' in ablation_type:
        print("   [Info] Transform: AugMix")
        train_transform = get_transforms(is_augmix=True)
    else:
        print("   [Info] Transform: Standard")
        train_transform = get_transforms(is_augmix=False)
        
    # 4. Build Datasets
    train_dataset = CornDiseaseDataset(
        root_dir=config.SOURCE_DATA_DIR,
        class_mapping=config.SOURCE_CLASSES,
        transform=train_transform
    )
    
    val_dataset = CornDiseaseDataset(
        root_dir=config.TARGET_DATA_DIR,
        class_mapping=config.TARGET_CLASSES,
        transform=get_val_transform()
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, 
                              num_workers=4, collate_fn=collate_fn_skip_errors)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, 
                            num_workers=4, collate_fn=collate_fn_skip_errors)
    
    # 5. Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=config.LR, weight_decay=1e-4)
    
    best_acc = 0.0
    epochs = 30 
    
    for epoch in range(epochs):
        train_loss, train_acc = train_ablation_epoch(
            model, train_loader, criterion, optimizer, device, ablation_type
        )
        val_acc = evaluate(model, val_loader, device)
        
        if val_acc > best_acc:
            best_acc = val_acc
            
        print(f"Ep {epoch+1:02d} | Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        
    print(f">> Best Val Acc for {ablation_type}: {best_acc:.4f}")
    return best_acc

# ==============================================================================
# Main Entry
# ==============================================================================

def main():
    device = config.DEVICE
    seed_everything(42)
    
    # Define configurations
    ablation_configs = [
        'Baseline (Vanilla)',
        'Baseline + AugMix',
        'Baseline + LabelSmoothing',
        'Baseline + Mixup'
    ]
    
    results = {}
    
    for name in ablation_configs:
        seed_everything(42) 
        acc = run_experiment(name, device)
        results[name] = acc
        
    print("\n" + "="*40)
    print("FINAL ABLATION STUDY RESULTS")
    print("="*40)
    print(f"{'Configuration':<30} | {'Target Acc':<10}")
    print("-" * 45)
    
    csv_file = "ablation_results_plantvillage.csv"
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', 'Accuracy'])
        
        for name, acc in results.items():
            print(f"{name:<30} | {acc:.4f}")
            writer.writerow([name, acc])
            
    print("-" * 45)
    print(f"Results saved to {csv_file}")

if __name__ == '__main__':
    main()
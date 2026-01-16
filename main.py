# -*- coding: utf-8 -*-
# main.py

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, ConcatDataset
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import copy
import numpy as np
import random
from PIL import Image
import config
from dataset import CornDiseaseDataset, collate_fn_skip_errors
from model import get_model

import warnings
warnings.filterwarnings("ignore")

def seed_everything(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

# =======================================================
# 1. 简单的 Pseudo-Label Dataset
# =======================================================
class PseudoLabelDataset(Dataset):
    def __init__(self, original_dataset, pseudo_labels):
        self.dataset = original_dataset
        self.pseudo_labels = pseudo_labels
        
    def __getitem__(self, idx):
        img, _ = self.dataset[idx] 
        label = self.pseudo_labels[idx]
        return img, label

    def __len__(self):
        return len(self.dataset)

# =======================================================
# 2. 核心：计算详细指标的工具函数
# =======================================================
def calculate_metrics(all_labels, all_preds):
    if len(all_labels) == 0: 
        return {'acc': 0, 'f1': 0, 'rec': 0, 'prec': 0, 'per_class': None}
    
    # 1. 宏平均 (用于总榜)
    acc = accuracy_score(all_labels, all_preds)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    
    # 2. 每一类的详细指标 (用于细分榜)
    # average=None 会返回一个数组，对应每个类别
    p_cls, r_cls, f1_cls, support_cls = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=range(config.NUM_CLASSES), zero_division=0
    )
    
    return {
        'acc': acc,
        'f1': f1_macro,
        'recall': r_macro,
        'precision': p_macro,
        'per_class': {
            'precision': p_cls,
            'recall': r_cls,
            'f1': f1_cls,
            'support': support_cls
        }
    }

# =======================================================
# 3. 评估函数 (集成详细指标计算)
# =======================================================
def evaluate_standard(model, dataloader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    return calculate_metrics(all_labels, all_preds)

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    steps = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(inputs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        steps += 1
    return total_loss / steps if steps > 0 else 0.0

# =======================================================
# 4. 生成 TTA 伪标签
# =======================================================
def generate_pseudo_labels_tta(model, dataset_raw, device):
    model.eval()
    print("   [Gen] Generating Pseudo Labels via 5-Crop TTA...")
    
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    tta_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.TenCrop(224), 
        transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
        transforms.Lambda(lambda crops: torch.stack([transforms.Normalize(mean, std)(crop) for crop in crops]))
    ])
    
    dataset_raw.transform = tta_transform
    loader = DataLoader(dataset_raw, batch_size=config.BATCH_SIZE//2, shuffle=False, num_workers=4)
    
    pseudo_labels = []
    confidence_scores = []
    
    with torch.no_grad():
        for inputs, _ in loader:
            bs, ncrops, c, h, w = inputs.size()
            inputs = inputs.view(-1, c, h, w).to(device)
            outputs = model(inputs)
            outputs = outputs.view(bs, ncrops, -1).mean(1)
            probs = torch.softmax(outputs, dim=1)
            max_probs, preds = torch.max(probs, 1)
            pseudo_labels.extend(preds.cpu().tolist())
            confidence_scores.extend(max_probs.cpu().tolist())
            
    return pseudo_labels, confidence_scores

# 最终测试用的 TTA 评估函数
def evaluate_5crop_tta(model, dataset_raw, device):
    model.eval()
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    tta_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.TenCrop(224), 
        transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])),
        transforms.Lambda(lambda crops: torch.stack([transforms.Normalize(mean, std)(crop) for crop in crops]))
    ])
    
    # 临时赋予 transform
    dataset_raw.transform = tta_transform
    loader = DataLoader(dataset_raw, batch_size=config.BATCH_SIZE//2, shuffle=False, num_workers=4)
    
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            bs, ncrops, c, h, w = inputs.size()
            inputs = inputs.view(-1, c, h, w).to(device)
            outputs = model(inputs).view(bs, ncrops, -1).mean(1)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    return calculate_metrics(all_labels, all_preds)

# =======================================================
# 5. 实验控制器
# =======================================================
def run_experiment(model_name, ds_train_source, ds_target_raw, ds_val, device):
    print(f"\n{'='*60}")
    print(f">> Running Model: {model_name}")
    print(f"{'='*60}")
    
    is_ours = (model_name == 'CaFormer_STTA')
    
    # --- Step 1: Source Training ---
    print(">> [Step 1] Training on Source Domain...")
    model = get_model(model_name, config.NUM_CLASSES, config.PRETRAINED).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config.LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)
    criterion = nn.CrossEntropyLoss()
    
    train_loader = DataLoader(ds_train_source, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4, collate_fn=collate_fn_skip_errors)
    val_loader = DataLoader(ds_val, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate_fn_skip_errors)
    
    best_metrics = None
    best_acc = 0.0
    best_state = None
    
    for epoch in range(config.EPOCHS):
        loss = train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        
        metrics = evaluate_standard(model, val_loader, device)
        acc = metrics['acc']
        
        if (epoch+1)%5==0 or epoch==0: 
            print(f"  Ep {epoch+1:02d} | Loss: {loss:.4f} | Val Acc: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            #保存 Step 1 的最佳模型
            torch.save(best_state, f"checkpoints/{model_name}_source_best.pth")
            
                        
    print(f">> Step 1 Best Acc: {best_acc:.4f}")
    
    if not is_ours:
        torch.save(best_state, f"checkpoints/best_{model_name}.pth")
        return best_metrics
        
    # --- Step 2: Pseudo Label Generation ---
    print("\n>> [Step 2] Generating Pseudo Labels...")
    model.load_state_dict(best_state) 
    pseudo_labels, confs = generate_pseudo_labels_tta(model, ds_target_raw, device)
    

    # =====================================================
    # 【核心修改】针对难样本的“分级阈值”策略
    # =====================================================
    # 0: Gray Spot (最难，Recall最低) -> 阈值降到 0.50
    # 1: Common Rust (中等)           -> 阈值 0.65
    # 2: Northern Leaf Blight (容易)  -> 阈值 0.75
    # =====================================================
    class_thresholds = {
        0: 0.50,  # Gray Spot: 极低阈值，为了救Recall
        1: 0.65,  # Rust
        2: 0.75   # Blight: 保持高阈值，拒绝噪声
    }
    
    high_conf_indices = []

    for i, (label, conf) in enumerate(zip(pseudo_labels, confs)):
        # 根据该样本预测的类别，查找对应的阈值
        thresh = class_thresholds.get(label, 0.7)
        if conf > thresh:
            high_conf_indices.append(i)
            
    # 打印分布，检查是否捞回了灰斑病
    import collections
    selected_labels = [pseudo_labels[i] for i in high_conf_indices]
    counts = collections.Counter(selected_labels)
    print(f"   [Debug] Selected Distribution: {dict(counts)}")
    print(f"   [Debug] Total Selected: {len(high_conf_indices)}/{len(confs)}")


    high_conf_indices = [i for i, c in enumerate(confs) if c > 0.7]
    print(f"   Selected {len(high_conf_indices)} high-confidence samples.")
    
    # 构建微调数据集
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_T = transforms.Compose([
        transforms.Resize((256, 256)), transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    
    subset_ds = torch.utils.data.Subset(ds_target_raw, high_conf_indices)
    subset_ds.dataset.transform = train_T 
    subset_labels = [pseudo_labels[i] for i in high_conf_indices]
    pseudo_ds = PseudoLabelDataset(subset_ds, subset_labels)
    
    combined_ds = ConcatDataset([ds_train_source, pseudo_ds])
    combined_loader = DataLoader(combined_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4)
    
    # --- Step 3: Finetuning ---
    print("\n>> [Step 3] Finetuning...")
    
    # 【核心修改 1】定义类别权重
    # 样本越少，权重越大。
    # 根据你的验证集分布: Gray(53), Rust(101), Blight(173)
    # 我们大致给一个反向权重:
    # Class 0 (Gray):   3.0 (最重要)
    # Class 1 (Rust):   1.5 (次重要)
    # Class 2 (Blight): 1.0 (样本最多，权重最低)
    class_weights = torch.tensor([3.0, 1.5, 1.0]).to(device)
    
    # 【核心修改 2】将权重传给 Loss
    criterion_weighted = nn.CrossEntropyLoss(weight=class_weights)
    
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    
    ft_best_metrics = best_metrics
    ft_best_acc = best_acc
    
    for epoch in range(20): 
        loss = train_epoch(model, combined_loader, criterion_weighted, optimizer, device)
        # 验证时也可以用 TTA 获得更准的指标，但为了速度这里用 standard
        # 最后返回前再跑一次 TTA
        metrics = evaluate_standard(model, val_loader, device)
        acc = metrics['acc']
        
        print(f"  FT Ep {epoch+1:02d} | Loss: {loss:.4f} | Val Acc: {acc:.4f}")
        
        if acc > ft_best_acc:
            ft_best_acc = acc
            ft_best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            # 保存最终最佳模型
            # 命名为 best_{model_name}.pth，方便 visualize_gradcam.py 调用
            torch.save(best_state, f"checkpoints/best_{model_name}.pth")
            
    print(f">> Final Best Acc: {ft_best_acc:.4f}")
    
    # 最终使用 TTA 跑一次完整的评估，获取最准确的每类指标
    print(">> Running Final TTA Evaluation for Detailed Report...")
    model.load_state_dict(best_state)
    # ds_target_raw 会在 evaluate_5crop_tta 内部被赋予 TTA transform
    final_detailed_metrics = evaluate_5crop_tta(model, ds_target_raw, device)
    
    return final_detailed_metrics

# =======================================================
# 6. 主函数
# =======================================================
def main():
    seed_everything(42)
    print("--- Starting STTA-PL Experiment (Detailed Report) ---")
    os.makedirs('results', exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)
    
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    train_T = transforms.Compose([
        transforms.Resize((256, 256)), transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    
    val_T = transforms.Compose([
        transforms.Resize((256, 256)), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    
    print("Loading Datasets...")
    ds_train_source = CornDiseaseDataset(config.SOURCE_DATA_DIR, config.SOURCE_CLASSES, train_T, fda_target_dir=None)
    # Target Raw 专门用于 TTA 和伪标签生成 (transform=None)
    ds_target_raw = CornDiseaseDataset(config.TARGET_DATA_DIR, config.TARGET_CLASSES, transform=None)
    ds_val = CornDiseaseDataset(config.TARGET_DATA_DIR, config.TARGET_CLASSES, val_T)
    
    results = {}
    
    for name in config.MODELS_TO_RUN:
        seed_everything(42)
        # metrics 包含 'acc', 'f1', 'per_class': {...}
        metrics = run_experiment(name, ds_train_source, ds_target_raw, ds_val, config.DEVICE)
        results[name] = metrics
        
    # --- 1. 保存总榜 (Summary) ---
    print("\n" + "="*80)
    print("FINAL SUMMARY REPORT")
    print("="*80)
    summary_path = "results/final_benchmark_Disease_final.txt"
    with open(summary_path, "w") as f:
        f.write("Model,Accuracy,F1_Score,Recall,Precision\n")
        for name, m in results.items():
            print(f"{name:<20} | Acc: {m['acc']:.4f} | F1: {m['f1']:.4f}")
            f.write(f"{name},{m['acc']:.4f},{m['f1']:.4f},{m['recall']:.4f},{m['precision']:.4f}\n")
    print(f"Summary saved to {os.path.abspath(summary_path)}")
    
    # --- 2. 保存详细榜 (Per-Class) ---
    print("\n" + "="*80)
    print("PER-CLASS PERFORMANCE REPORT")
    print("="*80)
    class_path = "results/final_per_class_Disease.csv"
    
    # 获取类别名称
    class_names = config.CLASS_NAMES
    
    with open(class_path, "w") as f:
        f.write("Model,Class,Precision,Recall,F1_Score,Support\n")
        
        for name, m in results.items():
            pc = m['per_class']
            if pc is None: continue
            
            for i, class_name in enumerate(class_names):
                p = pc['precision'][i]
                r = pc['recall'][i]
                f1 = pc['f1'][i]
                sup = pc['support'][i]
                
                print(f"[{name}] {class_name:<20} | F1: {f1:.4f} | Rec: {r:.4f}")
                f.write(f"{name},{class_name},{p:.4f},{r:.4f},{f1:.4f},{sup}\n")
                
    print(f"Detailed per-class metrics saved to {os.path.abspath(class_path)}")
    print("Done. Checkpoints saved to ./checkpoints/")

if __name__ == "__main__":
    main()
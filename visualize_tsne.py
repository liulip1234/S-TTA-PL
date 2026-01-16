# visualize_tsne.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
import config
from dataset import CornDiseaseDataset
from model import get_model
import torchvision.transforms as transforms
import torch.nn as nn
import os
# =======================================================
# 1. 核心修复：智能提取特征
# =======================================================
def extract_features(model, loader, device):
    model.eval()
    features = []
    labels = []
    
    # --- 步骤 A: 找到底层的 timm 模型 ---
    if hasattr(model, 'model'):
        # Ours (CaFormer_STTA)
        backbone = model.model
    elif hasattr(model, 'backbone'):
        # Baseline (CaFormer_Baseline)
        backbone = model.backbone
    else:
        # 其他情况
        backbone = model

    # --- 步骤 B: 智能替换 Head (防止 AttributeError) ---
    # 我们需要保存原始层以便后续恢复 (虽然脚本跑完就退出了，但这是好习惯)
    restore_ops = []

    # 1. 针对 CaFormer/MetaFormer (head 包含 global_pool 和 fc)
    if hasattr(backbone, 'head') and hasattr(backbone.head, 'fc'):
        print("   [Info] Detected CaFormer/MetaFormer structure. Replacing head.fc ...")
        original_fc = backbone.head.fc
        backbone.head.fc = nn.Identity() # 只替换 FC，保留 global_pool
        restore_ops.append(lambda: setattr(backbone.head, 'fc', original_fc))
        
    # 2. 针对 ResNet/EfficientNet (直接用 fc)
    elif hasattr(backbone, 'fc'):
        print("   [Info] Detected ResNet/EfficientNet structure. Replacing fc ...")
        original_fc = backbone.fc
        backbone.fc = nn.Identity()
        restore_ops.append(lambda: setattr(backbone, 'fc', original_fc))
        
    # 3. 针对 Swin/ViT (通常 head 就是 FC)
    elif hasattr(backbone, 'head'):
        print("   [Info] Detected Swin/ViT structure. Replacing head ...")
        original_head = backbone.head
        backbone.head = nn.Identity()
        restore_ops.append(lambda: setattr(backbone, 'head', original_head))
        
    else:
        print("   [Warning] Could not detect classifier layer. Using forward_features instead.")
    
    # --- 步骤 C: 提取特征 ---
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            
            # 如果上面没能成功替换 head，我们尝试用 forward_features
            if not restore_ops:
                # 获取未池化的特征图 (B, C, H, W) 或 (B, N, C)
                feats_map = backbone.forward_features(inputs)
                # 简单粗暴的全局平均池化
                if len(feats_map.shape) == 4: # (B, C, H, W) or (B, H, W, C)
                    feats = feats_map.mean(dim=(1, 2)) if feats_map.shape[-1] == feats_map.shape[1] else feats_map.mean(dim=(2, 3))
                elif len(feats_map.shape) == 3: # (B, N, C)
                    feats = feats_map.mean(dim=1)
                else:
                    feats = feats_map
            else:
                # 正常前向传播 (此时 FC 已是 Identity)
                feats = model(inputs)
            
            # 确保是 2D 张量 (Batch, Features)
            if len(feats.shape) > 2:
                feats = feats.flatten(1)
                
            features.append(feats.cpu().numpy())
            labels.append(targets.numpy())
    
    # --- 步骤 D: 恢复模型结构 ---
    for restore in restore_ops:
        restore()
    
    return np.concatenate(features), np.concatenate(labels)

def plot_tsne(features, labels, domain_labels, save_name):
    print("Running t-SNE (this may take a while)...")
    # perplexity 建议设为 30-50，init='pca' 通常更稳定
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    embeddings = tsne.fit_transform(features)
    
    # 图 1: 按 Domain 着色
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1], c=domain_labels, cmap='coolwarm', alpha=0.6, s=10)
    plt.legend(handles=scatter.legend_elements()[0], labels=['Source', 'Target'])
    plt.title("Feature Distribution by Domain")
    plt.savefig(save_name.replace(".png", "_domain.png"))
    plt.close()
    
    # 图 2: 按 Class 着色
    plt.figure(figsize=(10, 8))
    # 注意：Config 里的 CLASS_NAMES 可能有 3 个，但 labels 可能有 0-2
    unique_labels = np.unique(labels)
    scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1], c=labels, cmap='viridis', alpha=0.6, s=10)
    
    # 防止 Legend 报错
    try:
        legend_labels = [config.CLASS_NAMES[i] for i in unique_labels]
        plt.legend(handles=scatter.legend_elements()[0], labels=legend_labels)
    except:
        plt.legend()
        
    plt.title("Feature Distribution by Class")
    plt.savefig(save_name.replace(".png", "_class.png"))
    plt.close()
    print(f"Saved t-SNE plots to {save_name.replace('.png', '_*.png')}")

if __name__ == "__main__":
    device = config.DEVICE
    
    # 权重路径
    ckpt_path = "checkpoints/best_CaFormer_STTA.pth"
    
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint not found at {ckpt_path}")
        exit()

    print(f"Loading model from {ckpt_path}...")
    # Load Model (Ours)
    model = get_model('CaFormer_STTA', config.NUM_CLASSES, pretrained=False)
    
    # 尝试加载权重
    try:
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint)
    except Exception as e:
        print(f"Warning: Strict loading failed ({e}), trying strict=False")
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
            
    model.to(device)
    
    # Load Data
    val_T = transforms.Compose([
        transforms.Resize((256, 256)), 
        transforms.CenterCrop(224), 
        transforms.ToTensor(), 
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    ds_source = CornDiseaseDataset(config.SOURCE_DATA_DIR, config.SOURCE_CLASSES, val_T)
    ds_target = CornDiseaseDataset(config.TARGET_DATA_DIR, config.TARGET_CLASSES, val_T)
    
    # 为了看清，少取点样本
    BATCH_SIZE_TSNE = 32
    loader_s = DataLoader(ds_source, batch_size=BATCH_SIZE_TSNE, shuffle=True) 
    loader_t = DataLoader(ds_target, batch_size=BATCH_SIZE_TSNE, shuffle=True)
    
    # 提取特征
    print("Extracting Source features...")
    feats_s, labels_s = extract_features(model, loader_s, device)
    # 只取前 500 个点，防止图太乱
    feats_s, labels_s = feats_s[:500], labels_s[:500]
    
    print("Extracting Target features...")
    feats_t, labels_t = extract_features(model, loader_t, device)
    feats_t, labels_t = feats_t[:500], labels_t[:500]
    
    # 合并
    all_feats = np.concatenate([feats_s, feats_t])
    all_labels = np.concatenate([labels_s, labels_t])
    # 0=Source, 1=Target
    domain_labels = np.concatenate([np.zeros(len(feats_s)), np.ones(len(feats_t))]) 
    
    plot_tsne(all_feats, all_labels, domain_labels, "results/tsne_ours.png")
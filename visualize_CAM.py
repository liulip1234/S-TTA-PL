# visualize_gradcam.py
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
from PIL import Image
import os
from model import get_model 
import config

# =======================================================
# 1. 自动解包模型 (保持不变)
# =======================================================
def unwrap_model(model):
    if hasattr(model, 'stages'): return model
    if hasattr(model, 'model') and hasattr(model.model, 'stages'): return model.model
    if hasattr(model, 'backbone') and hasattr(model.backbone, 'stages'): return model.backbone
    if hasattr(model, 'module'): return unwrap_model(model.module)
    return model

# =======================================================
# 2. Transformer 维度重塑 (保持不变)
# =======================================================
def reshape_transform(tensor):
    if len(tensor.shape) == 4 and tensor.shape[1] < tensor.shape[3]: return tensor
    if len(tensor.shape) == 4 and tensor.shape[3] < tensor.shape[1]: return tensor.permute(0, 3, 1, 2)
    if len(tensor.shape) == 3:
        B, N, C = tensor.shape
        H = W = int(N ** 0.5) 
        result = tensor.reshape(B, H, W, C)
        result = result.permute(0, 3, 1, 2)
        return result
    return tensor

# =======================================================
# 3. 核心修复：增加 model_name 参数
# =======================================================
def visualize_grad_cam(model_name, model_path, img_path, save_name):
    device = config.DEVICE
    
    print(f">> Loading [{model_name}] from: {model_path}")
    
    # 【修复】根据传入的名称加载对应的模型结构
    # 这样才能匹配 checkpoint 里的 self.backbone 或 self.model 键名
    model = get_model(model_name, config.NUM_CLASSES, pretrained=False)
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        # 尝试严格加载
        model.load_state_dict(checkpoint, strict=True)
        print("   [Info] Weights loaded successfully (Strict Mode).")
    except Exception as e:
        print(f"   [Warning] Strict loading failed: {e}")
        print("   [Info] Trying partial loading (strict=False)...")
        # 如果是字典包含 state_dict
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
            
    model.to(device)
    model.eval()

    # 智能获取 Target Layer
    actual_model = unwrap_model(model)
    if hasattr(actual_model, 'stages'):
        target_layers = [actual_model.stages[-1].blocks[-1]]
    else:
        print("[Error] Could not find 'stages' in model.")
        return

    # 预处理图片
    if not os.path.exists(img_path):
        print(f"[Error] Image not found: {img_path}")
        return

    rgb_img = cv2.imread(img_path, 1)[:, :, ::-1] 
    rgb_img = cv2.resize(rgb_img, (224, 224))
    rgb_img = np.float32(rgb_img) / 255
    
    input_tensor = preprocess_image(
        rgb_img, 
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    ).to(device)

    # 生成 CAM
    try:
        cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_transform)
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1); plt.imshow(rgb_img); plt.title("Original Image"); plt.axis('off')
        plt.subplot(1, 2, 2); plt.imshow(visualization); plt.title(f"Grad-CAM ({model_name})"); plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_name)
        plt.close()
        print(f"   [Success] Saved to {save_name}")
        
    except Exception as e:
        print(f"   [Failed] GradCAM error: {e}")

if __name__ == "__main__":
    # --- 配置区域 ---
    # 1. 找一张目标域 (PlantDoc) 的测试图片路径
    # 请替换为你电脑上真实的路径
    test_img = "/home/dengyang/code/corn_classification/diseases/diseases/healthy/IMG_20180623_184856.jpg" 
    
    # 2. 你的模型权重路径
    baseline_ckpt = "checkpoints/best_caformer.pth" 
    ours_ckpt = "checkpoints/best_CaFormer_STTA.pth" # 或者是 best_CaFormer_STTA.pth
    
    # 3. 检查图片是否存在，否则没法跑
    # 这里为了演示，我假设你已经在代码里改好了 test_img 路径
    
    print("--- Generating Grad-CAM ---")
    
    # 1. 可视化 Baseline
    if os.path.exists(baseline_ckpt):
        # 【关键】传入 'caformer'，对应 CaFormer_Baseline 类
        visualize_grad_cam('caformer', baseline_ckpt, test_img, "results/vis_baseline.png")
    else:
        print(f"File not found: {baseline_ckpt}")

    # 2. 可视化 Ours
    if os.path.exists(ours_ckpt):
        # 【关键】传入 'CaFormer_STTA'，对应 CaFormer_STTA 类
        visualize_grad_cam('CaFormer_STTA', ours_ckpt, test_img, "results/vis_ours.png")
    else:
        print(f"File not found: {ours_ckpt}")
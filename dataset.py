# -*- coding: utf-8 -*-
# dataset.py
import os
import random
from glob import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

# 确保目录下有 utils_fda.py 文件，如果没有用到 FDA (Baseline阶段) 也建议保留此引用或在缺少时做 try-except
try:
    from utils_fda import FDA_source_to_target
except ImportError:
    # 如果还没有 utils_fda.py，定义一个 dummy 函数防止报错，方便先跑 Baseline
    def FDA_source_to_target(src, trg, L=0.1):
        return src

class CornDiseaseDataset(Dataset):
    def __init__(self, root_dir, class_mapping, transform=None, fda_target_dir=None):
        """
        Args:
            root_dir (str): 数据集根目录
            class_mapping (dict): 类别名称到 Label ID 的映射 (来自 config.py)
            transform (callable, optional): 图像预处理/增强
            fda_target_dir (str, optional): 目标域图片目录。
                                            如果不为 None，则开启 FDA (傅里叶域适应) 数据增强。
                                            如果为 None (默认)，则为纯净数据集 (Baseline 模式)。
        """
        self.root_dir = root_dir
        self.class_mapping = class_mapping
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # --- 1. FDA 风格迁移准备 ---
        self.fda_target_paths = []
        if fda_target_dir:
            print(f"    [FDA Enabled] Loading target style images from {fda_target_dir}...")
            # 递归查找所有 jpg/JPG 图片
            self.fda_target_paths = glob(os.path.join(fda_target_dir, "**", "*.jpg"), recursive=True)
            self.fda_target_paths.extend(glob(os.path.join(fda_target_dir, "**", "*.JPG"), recursive=True))
            
            if len(self.fda_target_paths) == 0:
                print("    [Warning] FDA target dir provided but no images found! FDA will be skipped.")
            else:
                print(f"    [FDA Enabled] Found {len(self.fda_target_paths)} style images.")

        # --- 2. 加载图像路径 ---
        # 核心逻辑：只遍历 class_mapping 中定义的 key (文件夹名)
        print(f"    Loading dataset from: {self.root_dir}")
        for class_name, label in self.class_mapping.items():
            folder_path = os.path.join(self.root_dir, class_name)
            
            # 检查文件夹是否存在
            if not os.path.exists(folder_path):
                print(f"    [Warning] Class folder not found: {folder_path} (Skipping...)")
                continue
                
            image_files = glob(os.path.join(folder_path, "*.jpg"))
            image_files.extend(glob(os.path.join(folder_path, "*.JPG")))
            
            # 打印加载信息，确认加载数量
            # print(f"      - Class '{class_name}' (Label {label}): {len(image_files)} images")
            
            for img_path in image_files:
                self.image_paths.append(img_path)
                self.labels.append(label)
        
        print(f"    Total images loaded: {len(self.image_paths)}")

        # 基础 Transform，用于 FDA 计算前的 Tensor 转换
        self.to_tensor = transforms.ToTensor()
        self.to_pil = transforms.ToPILImage()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            # 必须转为 RGB，防止灰度图或 RGBA 导致通道数不匹配
            image = Image.open(img_path).convert('RGB')
            
            # --- 3. 应用 FDA 风格迁移 (仅当 fda_target_dir 被设置时) ---
            if self.fda_target_paths and len(self.fda_target_paths) > 0:
                # 以 50% 的概率应用 FDA
                if random.random() < 0.5: 
                    # A. 随机选一张目标域风格图
                    trg_path = random.choice(self.fda_target_paths)
                    try:
                        trg_image = Image.open(trg_path).convert('RGB')
                        
                        # B. Resize 到相同大小 (FFT 要求尺寸一致)
                        trg_image = trg_image.resize(image.size)
                        
                        # C. 转换成 Tensor
                        img_t = self.to_tensor(image)
                        trg_t = self.to_tensor(trg_image)
                        
                        # D. 执行 FDA (随机 Beta 分布控制强度 L)
                        # L 越小，只交换极低频部分 (光照/整体色调)
                        # L 越大，交换更多纹理细节 (可能引入伪影)
                        beta = random.uniform(0.001, 0.05) 
                        img_fda = FDA_source_to_target(img_t, trg_t, L=beta)
                        
                        # E. 转回 PIL
                        image = self.to_pil(img_fda)
                    except Exception as e_fda:
                        # 如果 FDA 过程出错 (如图片损坏)，忽略 FDA，直接用原图
                        # print(f"FDA Error: {e_fda}")
                        pass
            # ------------------------------------

        except Exception as e:
            print(f"Error opening image {img_path}: {e}")
            return None, label 

        # 应用常规数据增强 (RandomCrop, Resize, Normalize 等)
        if self.transform:
            image = self.transform(image)

        return image, label

# --- 4. 辅助函数：处理 DataLoader 中的 None 值 ---
# 如果 __getitem__ 返回 None (图片损坏)，这个函数会把它们过滤掉，防止程序崩溃
def collate_fn_skip_errors(batch):
    batch = list(filter(lambda x: x[0] is not None, batch))
    if not batch:
        return torch.Tensor(), torch.Tensor()
    return torch.utils.data.dataloader.default_collate(batch)
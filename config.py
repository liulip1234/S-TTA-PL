# -*- coding: utf-8 -*-
# config.py
import torch

# =======================================================
# 1. 路径配置
# =======================================================
SOURCE_DATA_DIR = '/home/dengyang/code/corn_classification/PlantVillage_dataset/'

# --- 目标域切换 (请根据当前任务取消/添加注释) ---


# 【配置 A】: 使用 PlantDoc 数据集 (包含: 灰斑病, 锈病, 叶枯病 | 缺失: 健康)
TARGET_DATA_DIR = '/home/dengyang/code/corn_classification/PlantDoc-dataset/'
TARGET_CLASSES = {
    "Corn Gray leaf spot": 0,    # 对应源域: Corn___Cercospora_leaf_spot
    "Corn rust leaf": 1,         # 对应源域: Corn___Common_rust
    "Corn leaf blight": 2        # 对应源域: Corn___Northern_Leaf_Blight
}


'''
# 【配置 B】: 使用 Disease 数据集 (包含: 灰斑病, 锈病, 健康 | 缺失: 叶枯病)
TARGET_DATA_DIR = '/home/dengyang/code/corn_classification/diseases/diseases/'
TARGET_CLASSES = {
     "GrayLeafSpot": 0,         # 对应源域: Corn___Cercospora_leaf_spot
     "Rust": 1,                 # 对应源域: Corn___Common_rust
     "healthy": 2               # 对应源域: Corn___healthy
 }
'''

# =======================================================
# 2. 类别映射 (源域为基准)
# =======================================================
# 源域包含所有可能的4个类别，模型输出层将固定为4
SOURCE_CLASSES = {
    "Corn___Cercospora_leaf_spot": 0,  # 灰斑病
    "Corn___Common_rust": 1,           # 锈病
    "Corn___Northern_Leaf_Blight": 2  # 叶枯病
    #"Corn___healthy": 2                # 健康
}

# 用于显示/打印的类别名称列表 (索引对应 label id)
CLASS_NAMES = [
    "Gray Spot",           # Class 0
    "Common Rust",         # Class 1
    "Northern Leaf Blight"# Class 2
    #"Healthy"              # Class 3
]

NUM_CLASSES = len(CLASS_NAMES)  # 固定为 4


# =======================================================
# 3. 训练超参数
# =======================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 16
EPOCHS = 50            # Baseline 训练轮数
LR = 0.0001             # 学习率 (ResNet SGD 常用初始值)



# =======================================================
# 4. 模型选择
# =======================================================
'''
MODELS_TO_RUN = [
    'CaFormer_STTA',
    'caformer'
    
]
'''


MODELS_TO_RUN = [
    'CaFormer_STTA',
    'caformer',
    'resnet18', 
    'efficientnet', 
    'convnext', 
    'swin',
    'convnext_v2',  # 看看升级版能否超越 V1
    'fastvit',      # 苹果的混合架构
    'mobilenetv4',  # 谷歌最新移动端神作
    'starnet',       # CVPR 2024 高效网络
    # --- 2025 趋势代表 ---
    'ghostnetv3'  # 代表 "Ultra-Efficiency" 的极致
    
]


PRETRAINED = True      # 使用 ImageNet 预训练权重
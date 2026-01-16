# model.py
import torch
import torch.nn as nn
from torchvision import models
import timm  # 必须引入 timm 库

# =======================================================
# 1. 经典 Baseline: ResNet18
# =======================================================
class ResNet18_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(ResNet18_Baseline, self).__init__()
        from torchvision.models import ResNet18_Weights
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# 2. 现代 Baseline: EfficientNet-B0
# =======================================================
class EfficientNet_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(EfficientNet_Baseline, self).__init__()
        self.backbone = timm.create_model('efficientnet_b0', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# 3. 现代 Baseline: ConvNeXt-Tiny
# =======================================================
class ConvNeXt_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(ConvNeXt_Baseline, self).__init__()
        self.backbone = timm.create_model('convnext_tiny', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# 4. 现代 Baseline: Swin Transformer-Tiny
# =======================================================
class Swin_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(Swin_Baseline, self).__init__()
        self.backbone = timm.create_model('swin_tiny_patch4_window7_224', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# 5. ConvNeXt V2
# =======================================================
class ConvNeXtV2_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(ConvNeXtV2_Baseline, self).__init__()
        self.backbone = timm.create_model('convnextv2_tiny', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# 6. FastViT
# =======================================================
class FastViT_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(FastViT_Baseline, self).__init__()
        self.backbone = timm.create_model('fastvit_t8', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# 7. Baseline: CaFormer (Strong 22k Version)
# =======================================================
class CaFormer_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(CaFormer_Baseline, self).__init__()
        # 【核心修正】强制使用 22k 预训练权重！
        # 这是保证 Baseline 达到 0.57+ 的关键
        model_name = 'caformer_s18' 
        print(f"   [Model] Initializing CaFormer Baseline with Strong Weights: {model_name}")
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# 8. MobileNetV4
# =======================================================
class MobileNetV4_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(MobileNetV4_Baseline, self).__init__()
        self.backbone = timm.create_model('mobilenetv4_conv_small', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)
        
# =======================================================
# 9. StarNet
# =======================================================
class StarNet_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(StarNet_Baseline, self).__init__()
        self.backbone = timm.create_model('starnet_s1', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)
        
# =======================================================
# 10. MambaOut
# =======================================================
class MambaOut_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(MambaOut_Baseline, self).__init__()
        self.backbone = timm.create_model('mambaout_k_tiny', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# 11. GhostNetV3
# =======================================================
class GhostNetV3_Baseline(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(GhostNetV3_Baseline, self).__init__()
        self.backbone = timm.create_model('ghostnetv3_100', pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

# =======================================================
# Our Model: CaFormer_STTA (Strong 22k Version)
# =======================================================
class CaFormer_STTA(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(CaFormer_STTA, self).__init__()
        # 【核心修正】同样强制使用 22k 权重
        model_name = 'caformer_s18'
        print(f"   [Model] Initializing CaFormer_STTA with Strong Weights: {model_name}")
        self.model = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)

# =======================================================
# 模型工厂函数
# =======================================================
def get_model(model_name, num_classes, pretrained=True):
    if model_name == 'resnet18': return ResNet18_Baseline(num_classes, pretrained)
    elif model_name == 'efficientnet': return EfficientNet_Baseline(num_classes, pretrained)
    elif model_name == 'convnext': return ConvNeXt_Baseline(num_classes, pretrained)
    elif model_name == 'swin': return Swin_Baseline(num_classes, pretrained)
    elif model_name == 'convnext_v2': return ConvNeXtV2_Baseline(num_classes, pretrained)
    elif model_name == 'fastvit': return FastViT_Baseline(num_classes, pretrained)
    elif model_name == 'caformer': return CaFormer_Baseline(num_classes, pretrained)
    elif model_name == 'mobilenetv4': return MobileNetV4_Baseline(num_classes, pretrained)
    elif model_name == 'starnet': return StarNet_Baseline(num_classes, pretrained)
    elif model_name == 'mambaout': return MambaOut_Baseline(num_classes, pretrained)
    elif model_name == 'ghostnetv3': return GhostNetV3_Baseline(num_classes, pretrained)
    elif model_name == 'CaFormer_STTA': return CaFormer_STTA(num_classes, pretrained)                            
    else: raise ValueError(f"Unknown model name: {model_name}")
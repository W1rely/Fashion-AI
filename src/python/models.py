"""
模型架构模块
功能：定义 ResNet 和 RegNet 多任务模型
"""
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models

from config import Config


class SpatialAttention(nn.Module):
    """空间注意力模块"""
    
    def __init__(self, kernel_size: int = 7):
        """
        初始化空间注意力模块
        
        Args:
            kernel_size: 卷积核大小
        """
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        
        # 初始化权重
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        self.conv.weight.data.mul_(0.01)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征图 [B, C, H, W]
            
        Returns:
            注意力图 [B, 1, H, W]
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn_map = self.conv(torch.cat([avg_out, max_out], dim=1))
        return self.sigmoid(attn_map)


class MultiTaskResNetWithAttention(nn.Module):
    """带注意力机制的 ResNet18 多任务模型"""
    
    def __init__(self, task_config: Dict[str, int] = None):
        """
        初始化模型
        
        Args:
            task_config: 任务配置字典，键为任务名，值为类别数
        """
        super().__init__()
        
        if task_config is None:
            task_config = Config.TASK_CONFIG
        
        # 加载预训练的 ResNet18
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        
        # 添加空间注意力模块
        self.spatial_attn = SpatialAttention(kernel_size=7)
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 为每个任务创建独立的分类头
        in_features = backbone.fc.in_features
        self.heads = nn.ModuleDict({
            task: nn.Linear(in_features, num_class)
            for task, num_class in task_config.items()
        })
    
    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像 [B, 3, H, W]
            return_attn: 是否返回注意力图
            
        Returns:
            如果 return_attn=False: 返回输出字典
            如果 return_attn=True: 返回 (输出字典, 注意力图)
        """
        # 提取特征
        features = self.backbone(x)
        
        # 应用空间注意力
        attn_map = self.spatial_attn(features)
        attended_features = features + (features * attn_map)
        
        # 全局池化
        x_pooled = self.global_pool(attended_features)
        x_flat = torch.flatten(x_pooled, 1)
        
        # 各任务分类
        outputs = {task: head(x_flat) for task, head in self.heads.items()}
        
        if return_attn:
            return outputs, attn_map
        return outputs


class MultiTaskRegNetWithAttention(nn.Module):
    """带注意力机制的 RegNet 多任务模型"""
    
    def __init__(
        self,
        regnet_type: str = 'regnet_y_8gf',
        task_config: Dict[str, int] = None
    ):
        """
        初始化模型
        
        Args:
            regnet_type: RegNet 类型，'regnet_y_400mf' 或 'regnet_y_8gf'
            task_config: 任务配置字典
        """
        super().__init__()
        
        if task_config is None:
            task_config = Config.TASK_CONFIG
        
        # 根据类型选择 RegNet
        if regnet_type == 'regnet_y_400mf':
            backbone = models.regnet_y_400mf(
                weights=models.RegNet_Y_400MF_Weights.IMAGENET1K_V1
            )
            in_features = 440
        else:  # regnet_y_8gf
            backbone = models.regnet_y_8gf(
                weights=models.RegNet_Y_8GF_Weights.IMAGENET1K_V1
            )
            in_features = 2016
        
        # 提取特征部分（去掉最后的分类层）
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        
        # 添加空间注意力模块
        self.spatial_attn = SpatialAttention(kernel_size=7)
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 为每个任务创建独立的分类头
        self.heads = nn.ModuleDict({
            task: nn.Linear(in_features, num_class)
            for task, num_class in task_config.items()
        })
    
    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像 [B, 3, H, W]
            return_attn: 是否返回注意力图
            
        Returns:
            如果 return_attn=False: 返回输出字典
            如果 return_attn=True: 返回 (输出字典, 注意力图)
        """
        # 提取特征
        features = self.backbone(x)
        
        # 应用空间注意力
        attn_map = self.spatial_attn(features)
        attended_features = features + (features * attn_map)
        
        # 全局池化
        x_pooled = self.global_pool(attended_features)
        x_flat = torch.flatten(x_pooled, 1)
        
        # 各任务分类
        outputs = {task: head(x_flat) for task, head in self.heads.items()}
        
        if return_attn:
            return outputs, attn_map
        return outputs


def get_model(
    model_type: str,
    task_config: Dict[str, int] = None,
    device: torch.device = None
) -> nn.Module:
    """
    获取指定类型的模型
    
    Args:
        model_type: 模型类型 ('resnet18', 'regnet_y_8gf', 'regnet_y_400mf')
        task_config: 任务配置字典
        device: 运行设备
        
    Returns:
        模型实例
        
    Raises:
        ValueError: 不支持的模型类型
    """
    if task_config is None:
        task_config = Config.TASK_CONFIG
    
    if model_type == 'resnet18':
        model = MultiTaskResNetWithAttention(task_config)
    elif model_type in ['regnet_y_8gf', 'regnet_y_400mf']:
        model = MultiTaskRegNetWithAttention(model_type, task_config)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    if device is not None:
        model = model.to(device)
    
    return model

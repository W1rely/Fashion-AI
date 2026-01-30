"""
训练工具模块
功能：训练循环、评估、早停机制
"""
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config


def get_device() -> torch.device:
    """
    获取可用的计算设备
    
    Returns:
        torch.device: CUDA 设备（如果可用）或 CPU
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ 使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("✓ 使用 CPU")
    return device


class EarlyStopping:
    """早停机制类"""
    
    def __init__(
        self,
        patience: int = None,
        verbose: bool = False,
        path: str = 'checkpoint.pth'
    ):
        """
        初始化早停机制
        
        Args:
            patience: 容忍的 epoch 数，默认使用配置文件的值
            verbose: 是否打印详细信息
            path: 模型保存路径
        """
        if patience is None:
            patience = Config.EARLY_STOPPING_PATIENCE
        
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_acc_max = -np.inf
        self.path = path
    
    def __call__(self, val_acc: float, model: nn.Module) -> None:
        """
        检查是否需要早停
        
        Args:
            val_acc: 当前验证准确率
            model: 模型实例
        """
        if self.best_score is None:
            self.best_score = val_acc
            self.save_checkpoint(val_acc, model)
        elif val_acc < self.best_score:
            self.counter += 1
            if self.verbose:
                print(f'  EarlyStopping: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_acc
            self.save_checkpoint(val_acc, model)
            self.counter = 0
    
    def save_checkpoint(self, val_acc: float, model: nn.Module) -> None:
        """
        保存模型检查点
        
        Args:
            val_acc: 验证准确率
            model: 模型实例
        """
        if self.verbose:
            print(f'  保存模型 (准确率: {val_acc:.2f}%)')
        
        try:
            torch.save(model.state_dict(), self.path)
            self.val_acc_max = val_acc
        except Exception as e:
            print(f"⚠ 保存模型失败: {e}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, Dict[str, float]]:
    """
    训练一个 epoch
    
    Args:
        model: 模型实例
        loader: 数据加载器
        optimizer: 优化器
        criterion: 损失函数
        device: 运行设备
        
    Returns:
        (平均损失, 各任务损失字典)
    """
    model.train()
    total_loss = 0.0
    task_losses = {task: 0.0 for task in Config.ALL_ATTRS}
    task_counts = {task: 0 for task in Config.ALL_ATTRS}
    
    try:
        for images, labels_dict, _ in tqdm(loader, desc="Training", leave=False):
            images = images.to(device)
            labels_dict = {k: v.to(device) for k, v in labels_dict.items()}
            
            optimizer.zero_grad()
            outputs_dict = model(images)
            
            # 计算各任务损失
            batch_loss = 0.0
            valid_tasks = 0
            
            for task in Config.ALL_ATTRS:
                task_loss = criterion(outputs_dict[task], labels_dict[task])
                
                # 检查损失是否有效
                if not torch.isnan(task_loss):
                    batch_loss += task_loss
                    task_losses[task] += task_loss.item()
                    task_counts[task] += 1
                    valid_tasks += 1
            
            # 反向传播
            if valid_tasks > 0:
                batch_loss.backward()
                optimizer.step()
                total_loss += batch_loss.item()
        
        # 计算平均损失
        avg_task_losses = {
            task: task_losses[task] / task_counts[task] if task_counts[task] > 0 else 0.0
            for task in Config.ALL_ATTRS
        }
        
        return total_loss / len(loader), avg_task_losses
    
    except Exception as e:
        print(f"✗ 训练过程出错: {e}")
        raise


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    """
    评估模型性能
    
    Args:
        model: 模型实例
        loader: 数据加载器
        device: 运行设备
        
    Returns:
        各任务准确率字典
    """
    model.eval()
    correct = {task: 0 for task in Config.ALL_ATTRS}
    total = {task: 0 for task in Config.ALL_ATTRS}
    
    try:
        with torch.no_grad():
            for images, labels_dict, _ in tqdm(loader, desc="Evaluating", leave=False):
                images = images.to(device)
                labels_dict = {k: v.to(device) for k, v in labels_dict.items()}
                
                outputs_dict = model(images)
                
                # 计算各任务准确率
                for task in Config.ALL_ATTRS:
                    _, predicted = torch.max(outputs_dict[task], 1)
                    targets = labels_dict[task]
                    
                    # 只计算有效标签（忽略 -1）
                    mask = targets != -1
                    if mask.sum() > 0:
                        correct[task] += (predicted[mask] == targets[mask]).sum().item()
                        total[task] += mask.sum().item()
        
        # 计算准确率
        accuracies = {
            task: (100.0 * correct[task] / total[task]) if total[task] > 0 else 0.0
            for task in Config.ALL_ATTRS
        }
        
        return accuracies
    
    except Exception as e:
        print(f"✗ 评估过程出错: {e}")
        raise


def get_optimizer(
    model: nn.Module,
    learning_rate: float = None
) -> optim.Optimizer:
    """
    获取优化器
    
    Args:
        model: 模型实例
        learning_rate: 学习率，默认使用配置文件的值
        
    Returns:
        Adam 优化器
    """
    if learning_rate is None:
        learning_rate = Config.LEARNING_RATE
    
    return optim.Adam(model.parameters(), lr=learning_rate)


def get_criterion() -> nn.Module:
    """
    获取损失函数
    
    Returns:
        交叉熵损失函数（忽略 -1 标签）
    """
    return nn.CrossEntropyLoss(ignore_index=-1)


def load_model(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device
) -> nn.Module:
    """
    加载模型权重
    
    Args:
        model: 模型实例
        checkpoint_path: 检查点文件路径
        device: 运行设备
        
    Returns:
        加载权重后的模型
        
    Raises:
        FileNotFoundError: 检查点文件不存在
    """
    try:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")
        
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"✓ 成功加载模型: {checkpoint_path}")
        
        return model
    
    except Exception as e:
        print(f"✗ 加载模型失败: {e}")
        raise

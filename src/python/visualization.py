"""
可视化和结果保存模块
功能：保存训练结果、生成图表、可视化注意力热力图
遵循代码规范：模块化设计、异常处理、文档字符串、类型提示
"""
import os
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms

from config import Config


def save_results_to_csv(
    all_results: Dict[str, Dict],
    save_dir: str
) -> None:
    """
    将训练结果保存为 CSV 文件
    
    Args:
        all_results: 所有实验结果字典
        save_dir: 保存目录
    """
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        for exp_name, results in all_results.items():
            if not results['epochs']:
                continue
            
            # 构建 DataFrame
            data = {'Epoch': results['epochs']}
            data['Train_Loss'] = results['train_losses']
            
            # 添加每个任务的训练损失
            for task, losses in results['train_task_losses'].items():
                data[f'Train_Loss_{task}'] = losses
            
            # 添加每个任务的验证准确率
            for task, accs in results['val_accs'].items():
                data[f'Val_Acc_{task}'] = accs
            
            # 添加平均验证准确率
            avg_accs = [
                np.mean(list(v))
                for v in zip(*results['val_accs'].values())
            ]
            data['Avg_Val_Acc'] = avg_accs
            
            df = pd.DataFrame(data)
            csv_file = os.path.join(save_dir, f'{exp_name}_epoch_results.csv')
            df.to_csv(csv_file, index=False)
            print(f"✓ CSV saved: {csv_file}")
    
    except Exception as e:
        print(f"✗ 保存 CSV 失败: {e}")


def visualize_attention(
    model: nn.Module,
    dataset: Dataset,
    indices: List[int],
    save_dir: str,
    device: torch.device
) -> None:
    """
    生成并保存模型注意力热力图
    
    Args:
        model: 模型实例
        dataset: 数据集
        indices: 要可视化的样本索引列表
        save_dir: 保存目录
        device: 运行设备
    """
    try:
        model.eval()
        print(f"\n{'='*70}")
        print(f"生成注意力热力图，共 {len(indices)} 张图片...")
        print(f"{'='*70}")
        
        # 反归一化变换
        inv_normalize = transforms.Compose([
            transforms.Normalize(
                mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                std=[1/0.229, 1/0.224, 1/0.225]
            )
        ])
        
        os.makedirs(save_dir, exist_ok=True)
        
        for idx in indices:
            img_tensor, labels, img_path = dataset[idx]
            
            # 前向传播
            img_input = img_tensor.unsqueeze(0).to(device)
            with torch.no_grad():
                outputs, attn_map = model(img_input, return_attn=True)
            
            # 处理注意力图
            attn_map = attn_map.squeeze().cpu().numpy()
            attn_map = cv2.resize(attn_map, Config.IMG_SIZE)
            
            # 归一化注意力图
            min_val, max_val = attn_map.min(), attn_map.max()
            range_val = max_val - min_val
            
            if range_val < 0.05:
                print(f"⚠ 低注意力方差 ({range_val:.4f}): {os.path.basename(img_path)}")
                norm_attn_map = np.zeros_like(attn_map)
            else:
                norm_attn_map = (attn_map - min_val) / (range_val + 1e-8)
            
            # 恢复原图
            ori_img = inv_normalize(img_tensor).permute(1, 2, 0).cpu().numpy()
            ori_img = np.clip(ori_img, 0, 1)
            ori_img = (ori_img * 255).astype(np.uint8)
            
            # 生成热力图
            heatmap = cv2.applyColorMap(
                np.uint8(255 * norm_attn_map),
                cv2.COLORMAP_JET
            )
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            
            # 叠加
            superimposed_img = cv2.addWeighted(ori_img, 0.6, heatmap, 0.4, 0)
            
            # 绘制
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.imshow(ori_img)
            plt.title("原始图片")
            plt.axis('off')
            
            plt.subplot(1, 2, 2)
            plt.imshow(superimposed_img)
            plt.title("注意力热力图")
            plt.axis('off')
            
            filename = os.path.basename(img_path)
            save_path = os.path.join(save_dir, f"attention_{filename}")
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()
            print(f"  ✓ {os.path.basename(save_path)}")
        
        print(f"✓ 热力图已保存到: {save_dir}\n")
    
    except Exception as e:
        print(f"✗ 生成注意力热力图失败: {e}")


def plot_training_results(
    all_results: Dict[str, Dict],
    save_path: str,
    title: str = "Training Results"
) -> None:
    """
    绘制训练结果对比图
    
    Args:
        all_results: 所有实验结果字典
        save_path: 保存路径
        title: 图表标题
    """
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(title, fontsize=16)
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(all_results)))
        
        # 绘制训练损失和验证准确率曲线
        for idx, (exp_name, results) in enumerate(all_results.items()):
            if results['epochs']:
                # 计算平均验证准确率
                accs = [
                    np.mean(list(v))
                    for v in zip(*results['val_accs'].values())
                ]
                
                axes[0, 0].plot(
                    results['epochs'],
                    results['train_losses'],
                    label=exp_name,
                    color=colors[idx]
                )
                axes[0, 1].plot(
                    results['epochs'],
                    accs,
                    label=exp_name,
                    color=colors[idx]
                )
        
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Train Loss')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].legend(fontsize=9)
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].set_title('Validation Accuracy')
        axes[0, 1].legend(fontsize=9)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 最终准确率对比
        final_accs = []
        exp_names = []
        for exp_name, results in all_results.items():
            if results['epochs']:
                accs = [
                    np.mean(list(v))
                    for v in zip(*results['val_accs'].values())
                ]
                final_accs.append(accs[-1])
                exp_names.append(exp_name.replace('_', ' '))
        
        axes[1, 0].bar(
            range(len(final_accs)),
            final_accs,
            color=colors[:len(final_accs)]
        )
        axes[1, 0].set_xticks(range(len(final_accs)))
        axes[1, 0].set_xticklabels(exp_names, rotation=30, ha='right', fontsize=10)
        axes[1, 0].set_ylabel('Final Accuracy (%)')
        axes[1, 0].set_title('Final Accuracy Comparison')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"✓ 对比图已保存到: {save_path}")
    
    except Exception as e:
        print(f"✗ 绘制对比图失败: {e}")


class ResultsLogger:
    """训练结果记录器"""
    
    def __init__(self):
        """初始化记录器"""
        self.epochs: List[int] = []
        self.train_losses: List[float] = []
        self.train_task_losses: Dict[str, List[float]] = {}
        self.val_accs: Dict[str, List[float]] = {}
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        task_losses: Dict[str, float],
        val_accs: Dict[str, float]
    ) -> None:
        """
        记录一个 epoch 的结果
        
        Args:
            epoch: epoch 编号
            train_loss: 训练损失
            task_losses: 各任务训练损失
            val_accs: 各任务验证准确率
        """
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        
        # 记录任务损失
        for task, loss in task_losses.items():
            if task not in self.train_task_losses:
                self.train_task_losses[task] = []
            self.train_task_losses[task].append(loss)
        
        # 记录任务准确率
        for task, acc in val_accs.items():
            if task not in self.val_accs:
                self.val_accs[task] = []
            self.val_accs[task].append(acc)
    
    def get_results(self) -> Dict:
        """获取所有记录结果"""
        return {
            'epochs': self.epochs,
            'train_losses': self.train_losses,
            'train_task_losses': self.train_task_losses,
            'val_accs': self.val_accs
        }
    
    def print_epoch_summary(self, epoch: int, total_epochs: int) -> None:
        """
        打印 epoch 摘要
        
        Args:
            epoch: 当前 epoch
            total_epochs: 总 epoch 数
        """
        if not self.epochs:
            return
        
        idx = -1  # 最后一个记录
        avg_loss = self.train_losses[idx]
        
        # 计算平均验证准确率
        avg_val_acc = np.mean([
            accs[idx] for accs in self.val_accs.values()
        ])
        
        print(f"\nEpoch {epoch}/{total_epochs}")
        print(f"  整体指标: Loss={avg_loss:.4f} | 平均准确率={avg_val_acc:.2f}%")
        
        print(f"  训练损失 (各任务):")
        for task in Config.ALL_ATTRS:
            if task in self.train_task_losses:
                print(f"    {task:<25}: {self.train_task_losses[task][idx]:.4f}")
        
        print(f"  验证准确率 (各任务):")
        for task in Config.ALL_ATTRS:
            if task in self.val_accs:
                print(f"    {task:<25}: {self.val_accs[task][idx]:.2f}%")

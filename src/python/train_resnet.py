"""
ResNet18 模型训练主程序
功能：使用热力图增强数据训练 ResNet18 多任务模型
"""
import os
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import Config
from dataset import (
    load_and_process_data,
    split_train_val,
    get_transforms,
    FashionMultiTaskDataset
)
from models import get_model
from train_utils import (
    train_one_epoch,
    evaluate,
    get_optimizer,
    get_criterion,
    EarlyStopping,
    load_model
)
from visualization import (
    save_results_to_csv,
    visualize_attention,
    plot_training_results,
    ResultsLogger
)
from utils import detect_device


def run_experiment(
    exp_config: Dict,
    df_train,
    df_val,
    train_tfm,
    val_tfm,
    device: torch.device
):
    """
    运行单个实验
    
    Args:
        exp_config: 实验配置字典
        df_train: 训练集 DataFrame
        df_val: 验证集 DataFrame
        train_tfm: 训练数据变换
        val_tfm: 验证数据变换
        device: 运行设备
        
    Returns:
        (结果字典, 模型路径, 验证数据集)
    """
    print(f"\n{'='*70}")
    print(f"实验: {exp_config['name']}")
    print(f"{'='*70}")
    print(f"模型: {exp_config['model_type']}")
    print(f"使用热力图: {exp_config['use_heatmap']}")
    if exp_config['use_heatmap']:
        print(f"热力图方法: {exp_config['heatmap_method']}")
    
    # 选择数据路径
    data_root = Config.DATA_ROOT
    if exp_config['use_heatmap']:
        data_root = Config.get_heatmap_root(exp_config['heatmap_method'])
    print(f"数据路径: {data_root}")
    
    try:
        # 创建数据集
        train_ds = FashionMultiTaskDataset(df_train, data_root, transform=train_tfm)
        val_ds = FashionMultiTaskDataset(df_val, data_root, transform=val_tfm)
        
        train_loader = DataLoader(
            train_ds,
            batch_size=exp_config.get('batch_size', Config.BATCH_SIZE),
            shuffle=True,
            num_workers=Config.NUM_WORKERS,
            pin_memory=Config.PIN_MEMORY,
            persistent_workers=Config.PERSISTENT_WORKERS,
            prefetch_factor=Config.PREFETCH_FACTOR
        )
        
        val_loader = DataLoader(
            val_ds,
            batch_size=exp_config.get('batch_size', Config.BATCH_SIZE),
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=Config.PIN_MEMORY,
            persistent_workers=Config.PERSISTENT_WORKERS
        )
        
        # 创建模型
        model = get_model(exp_config['model_type'], device=device)
        print(f"✓ 模型已加载 (设备: {device})\n")
        
        # 训练配置
        criterion = get_criterion()
        optimizer = get_optimizer(model)
        best_model_path = os.path.join(Config.SAVE_DIR, f"best_{exp_config['name']}.pth")
        early_stopping = EarlyStopping(verbose=True, path=best_model_path)
        
        # 训练循环
        results_logger = ResultsLogger()
        num_epochs = exp_config.get('epochs', Config.NUM_EPOCHS)
        
        for epoch in range(num_epochs):
            # 训练一个 epoch
            avg_loss, task_losses = train_one_epoch(
                model, train_loader, optimizer, criterion, device
            )
            
            # 评估
            accs = evaluate(model, val_loader, device)
            avg_val_acc = np.mean(list(accs.values()))
            
            # 记录结果
            results_logger.log_epoch(epoch + 1, avg_loss, task_losses, accs)
            results_logger.print_epoch_summary(epoch + 1, num_epochs)
            
            # 早停检查
            early_stopping(avg_val_acc, model)
            if early_stopping.early_stop:
                print(f"\n早停触发于第 {epoch + 1} epoch")
                break
        
        print(f"\n✓ 实验完成。模型已保存到 {best_model_path}")
        
        return results_logger.get_results(), best_model_path, val_ds
    
    except Exception as e:
        print(f"\n✗ 实验失败: {e}")
        raise


def main() -> None:
    """主函数：ResNet18 训练流程"""
    print("\n" + "="*70)
    print("ResNet18 热力图数据增强训练")
    print("="*70)
    
    try:
        # 创建必要目录
        Config.create_directories()
        
        # 检测设备
        device = detect_device()
        
        # 加载数据
        df_all = load_and_process_data(Config.LABEL_PATH)
        df_train, df_val = split_train_val(df_all)
        
        # 获取数据变换
        train_tfm, val_tfm = get_transforms()
        
        # 定义 ResNet18 实验
        experiments: List[Dict] = [
            {
                'name': 'ResNet18_NoHeatmap',
                'model_type': 'resnet18',
                'use_heatmap': False,
                'heatmap_method': None,
                'batch_size': Config.BATCH_SIZE,
                'epochs': Config.NUM_EPOCHS
            },
            {
                'name': 'ResNet18_Heatmap_Combined',
                'model_type': 'resnet18',
                'use_heatmap': True,
                'heatmap_method': 'combined',
                'batch_size': Config.BATCH_SIZE,
                'epochs': Config.NUM_EPOCHS
            },
            {
                'name': 'ResNet18_Heatmap_RGB',
                'model_type': 'resnet18',
                'use_heatmap': True,
                'heatmap_method': 'rgb',
                'batch_size': Config.BATCH_SIZE,
                'epochs': Config.NUM_EPOCHS
            },
        ]
        
        # 运行所有实验
        all_results = {}
        val_ds = None
        
        for exp_config in experiments:
            results, model_path, val_ds = run_experiment(
                exp_config, df_train, df_val, train_tfm, val_tfm, device
            )
            all_results[exp_config['name']] = results
        
        # 保存结果为 CSV
        print("\n保存结果到 CSV...")
        save_results_to_csv(all_results, Config.REPORT_DIR)
        
        # 生成对比图
        print("\n生成 ResNet18 对比图...")
        plot_path = os.path.join(Config.REPORT_DIR, 'resnet18_results.png')
        plot_training_results(
            all_results,
            plot_path,
            title='ResNet18 Training Results'
        )
        
        # 生成注意力热力图
        print("\n加载最佳模型并生成注意力热力图...")
        last_exp = experiments[-1]
        best_model_path = os.path.join(Config.SAVE_DIR, f"best_{last_exp['name']}.pth")
        
        if os.path.exists(best_model_path) and val_ds is not None:
            final_model = get_model(last_exp['model_type'], device=device)
            final_model = load_model(final_model, best_model_path, device)
            
            # 从验证集中随机选择 5 张图片
            sample_indices = np.random.choice(
                len(val_ds),
                min(5, len(val_ds)),
                replace=False
            )
            attn_save_dir = os.path.join(Config.REPORT_DIR, 'attention_heatmaps')
            visualize_attention(final_model, val_ds, sample_indices, attn_save_dir, device)
        
        print("\n" + "="*70)
        print("✓ ResNet18 training completed!")
        print("="*70)
    
    except Exception as e:
        print(f"\n✗ 训练失败: {e}")
        raise


if __name__ == '__main__':
    main()

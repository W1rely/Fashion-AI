"""
数据集模块
功能：定义数据集类和数据加载函数
"""
import os
from typing import Dict, Tuple, List

import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from config import Config


def load_and_process_data(label_path: str) -> pd.DataFrame:
    """
    加载和预处理标签数据
    
    Args:
        label_path: 标签文件路径
        
    Returns:
        处理后的 DataFrame，每行为一张图片，列为各任务标签
        
    Raises:
        FileNotFoundError: 标签文件不存在
        ValueError: 数据格式错误
    """
    try:
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"标签文件不存在: {label_path}")
        
        print(f"Loading labels from: {label_path}")
        
        # 读取 CSV
        df = pd.read_csv(
            label_path,
            header=None,
            names=['rel_path', 'attr', 'label_code']
        )
        
        # 提取标签索引（找到 'y' 的位置）
        df['label_idx'] = df['label_code'].apply(lambda x: str(x).find('y'))
        
        # 转换为多任务格式
        print("Transforming to multi-task format...")
        df_pivot = df.pivot(index='rel_path', columns='attr', values='label_idx')
        df_pivot = df_pivot.fillna(-1).astype(int)
        
        # 确保所有任务都存在
        for task in Config.ALL_ATTRS:
            if task not in df_pivot.columns:
                df_pivot[task] = -1
        
        print(f"✓ Processed {len(df_pivot)} unique images")
        return df_pivot
    
    except Exception as e:
        raise ValueError(f"数据加载失败: {e}")


class FashionMultiTaskDataset(Dataset):
    """
    时尚属性多任务数据集
    直接读取预处理的热力图增强图像
    """
    
    def __init__(
        self,
        df_pivot: pd.DataFrame,
        data_root: str,
        transform: transforms.Compose = None
    ):
        """
        初始化数据集
        
        Args:
            df_pivot: 包含图片路径和标签的 DataFrame
            data_root: 数据根目录
            transform: 图像变换操作
        """
        self.img_paths: List[str] = df_pivot.index.tolist()
        self.labels: torch.Tensor = df_pivot[Config.ALL_ATTRS].values
        self.data_root: str = data_root
        self.transform: transforms.Compose = transform
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.img_paths)
    
    def __getitem__(
        self,
        idx: int
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], str]:
        """
        获取单个样本
        
        Args:
            idx: 样本索引
            
        Returns:
            (图像张量, 标签字典, 图像路径)
        """
        rel_path = self.img_paths[idx]
        path = os.path.join(self.data_root, rel_path)
        label_vec = self.labels[idx]
        
        try:
            # 尝试加载图像
            image = Image.open(path).convert('RGB')
        except Exception as e:
            # 加载失败时创建黑色图像
            print(f"⚠ 无法加载图片 {path}: {e}")
            image = Image.new('RGB', Config.IMG_SIZE, (0, 0, 0))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        # 构建标签字典
        label_dict = {
            task: torch.tensor(label_vec[i], dtype=torch.long)
            for i, task in enumerate(Config.ALL_ATTRS)
        }
        
        return image, label_dict, path


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    获取训练和验证的数据变换
    
    Returns:
        (训练变换, 验证变换)
    """
    train_transform = transforms.Compose([
        transforms.Resize(Config.IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(Config.NORM_MEAN, Config.NORM_STD)
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(Config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(Config.NORM_MEAN, Config.NORM_STD)
    ])
    
    return train_transform, val_transform


def split_train_val(
    df_all: pd.DataFrame,
    train_ratio: float = None,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    划分训练集和验证集
    
    Args:
        df_all: 完整数据集
        train_ratio: 训练集比例，默认使用配置文件中的值
        random_state: 随机种子
        
    Returns:
        (训练集 DataFrame, 验证集 DataFrame)
    """
    if train_ratio is None:
        train_ratio = Config.TRAIN_VAL_SPLIT
    
    # 随机打乱
    df_shuffled = df_all.sample(frac=1, random_state=random_state)
    
    # 划分
    train_size = int(train_ratio * len(df_shuffled))
    df_train = df_shuffled.iloc[:train_size]
    df_val = df_shuffled.iloc[train_size:]
    
    print(f"✓ 训练集: {len(df_train)} 张图片")
    print(f"✓ 验证集: {len(df_val)} 张图片")
    
    return df_train, df_val

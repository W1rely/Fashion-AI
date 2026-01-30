"""
配置文件：存储所有超参数和路径配置
"""
import os
from typing import Dict, List, Tuple


class Config:
    """全局配置类，集中管理所有超参数和路径配置"""
    
    # ==================== 路径配置 ====================
    PROJECT_ROOT: str = "/root/autodl-tmp/"
    DATA_ROOT: str = os.path.join(PROJECT_ROOT, "data/round1_fashionAI_attributes_train/base")
    LABEL_PATH: str = os.path.join(DATA_ROOT, "Annotations/label.csv")
    
    # 热力图数据路径
    HEATMAP_ROOTS: Dict[str, str] = {
        'combined': os.path.join(PROJECT_ROOT, "data/round1_fashionAI_attributes_train/heatmap_combined_224"),
        'rgb': os.path.join(PROJECT_ROOT, "data/round1_fashionAI_attributes_train/heatmap_rgb_224"),
        'connectivity': os.path.join(PROJECT_ROOT, "data/round1_fashionAI_attributes_train/heatmap_connectivity_224"),
        'saliency': os.path.join(PROJECT_ROOT, "data/round1_fashionAI_attributes_train/heatmap_saliency_224"),
    }
    
    # 保存路径
    SAVE_DIR: str = os.path.join(PROJECT_ROOT, "saved/multitask_attention_model")
    REPORT_DIR: str = os.path.join(PROJECT_ROOT, "report/heatmaps")
    
    # ==================== 训练超参数 ====================
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-4
    NUM_EPOCHS: int = 15
    TRAIN_VAL_SPLIT: float = 0.9
    EARLY_STOPPING_PATIENCE: int = 3
    
    # ==================== 数据加载参数 ====================
    NUM_WORKERS: int = 16
    PIN_MEMORY: bool = True
    PERSISTENT_WORKERS: bool = True
    PREFETCH_FACTOR: int = 2
    
    # ==================== 图像处理参数 ====================
    IMG_SIZE: Tuple[int, int] = (224, 224)
    NORM_MEAN: List[float] = [0.485, 0.456, 0.406]
    NORM_STD: List[float] = [0.229, 0.224, 0.225]
    
    # ==================== 任务配置 ====================
    TASK_CONFIG: Dict[str, int] = {
        'skirt_length_labels': 6,
        'coat_length_labels': 8,
        'collar_design_labels': 5,
        'lapel_design_labels': 5,
        'neck_design_labels': 5,
        'neckline_design_labels': 10,
        'pant_length_labels': 6,
        'sleeve_length_labels': 9
    }
    
    ALL_ATTRS: List[str] = list(TASK_CONFIG.keys())
    
    # ==================== 热力图生成参数 ====================
    HEATMAP_TARGET_TYPES: List[str] = ['combined', 'rgb']
    HEATMAP_ALPHA: float = 0.7  # 原图权重
    HEATMAP_BETA: float = 0.3   # 热力图权重
    
    # 热力图融合权重
    HEATMAP_WEIGHTS: Dict[str, float] = {
        'rgb': 0.3,
        'connectivity': 0.4,
        'saliency': 0.3
    }
    
    @classmethod
    def get_heatmap_root(cls, method: str = None) -> str:
        """
        获取热力图数据路径
        
        Args:
            method: 热力图方法名称，如 'combined', 'rgb' 等
            
        Returns:
            str: 数据路径
        """
        if method is None:
            return cls.DATA_ROOT
        return cls.HEATMAP_ROOTS.get(method, cls.DATA_ROOT)
    
    @classmethod
    def create_directories(cls) -> None:
        """创建必要的目录"""
        os.makedirs(cls.SAVE_DIR, exist_ok=True)
        os.makedirs(cls.REPORT_DIR, exist_ok=True)
        for root in cls.HEATMAP_ROOTS.values():
            os.makedirs(root, exist_ok=True)

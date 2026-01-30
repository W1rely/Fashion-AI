"""
热力图预处理模块
功能：为训练数据生成热力图增强图像，提升模型性能
"""
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple, Dict

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import Config


class HeatmapGenerator:
    """热力图生成器类，包含多种热力图生成方法"""
    
    @staticmethod
    def rgb_component_heatmap(image_np: np.ndarray) -> np.ndarray:
        """
        基于 RGB 分量差异生成热力图
        
        Args:
            image_np: BGR 格式的图像数组
            
        Returns:
            归一化后的热力图 (0-255)
        """
        try:
            r = image_np[:, :, 0].astype(float)
            g = image_np[:, :, 1].astype(float)
            b = image_np[:, :, 2].astype(float)
            
            heatmap = np.abs(r - g) + np.abs(g - b) + np.abs(r - b)
            return cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        except Exception as e:
            raise ValueError(f"RGB 热力图生成失败: {e}")
    
    @staticmethod
    def connectivity_heatmap(image_np: np.ndarray) -> np.ndarray:
        """
        基于 Sobel 边缘检测生成连接性热力图
        
        Args:
            image_np: BGR 格式的图像数组
            
        Returns:
            归一化后的热力图 (0-255)
        """
        try:
            gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            
            heatmap = np.sqrt(sobelx**2 + sobely**2)
            return cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        except Exception as e:
            raise ValueError(f"连接性热力图生成失败: {e}")
    
    @staticmethod
    def saliency_heatmap(image_np: np.ndarray) -> np.ndarray:
        """
        基于高斯差分 (DoG) 生成显著性热力图
        
        Args:
            image_np: BGR 格式的图像数组
            
        Returns:
            归一化后的热力图 (0-255)
        """
        try:
            gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            g1 = cv2.GaussianBlur(gray, (5, 5), 1.0)
            g2 = cv2.GaussianBlur(gray, (5, 5), 2.0)
            
            dog = np.abs(g1 - g2)
            return cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        except Exception as e:
            raise ValueError(f"显著性热力图生成失败: {e}")
    
    @staticmethod
    def combined_heatmap(image_np: np.ndarray) -> np.ndarray:
        """
        组合多种热力图方法生成综合热力图
        
        Args:
            image_np: BGR 格式的图像数组
            
        Returns:
            归一化后的综合热力图 (0-255)
        """
        try:
            h1 = HeatmapGenerator.rgb_component_heatmap(image_np)
            h2 = HeatmapGenerator.connectivity_heatmap(image_np)
            h3 = HeatmapGenerator.saliency_heatmap(image_np)
            
            weights = Config.HEATMAP_WEIGHTS
            combined = (
                h1.astype(float) * weights['rgb'] +
                h2.astype(float) * weights['connectivity'] +
                h3.astype(float) * weights['saliency']
            ).astype(np.uint8)
            
            return combined
        except Exception as e:
            raise ValueError(f"综合热力图生成失败: {e}")


def process_single_image(args: Tuple) -> None:
    """
    处理单张图片的函数，用于多进程并行处理
    
    Args:
        args: 包含 (相对路径, 源根目录, 目标根目录, 方法名, 图像尺寸) 的元组
    """
    rel_path, src_root, dst_root, method, img_size = args
    
    src_path = os.path.join(src_root, rel_path)
    dst_path = os.path.join(dst_root, rel_path)
    
    # 如果已存在则跳过
    if os.path.exists(dst_path):
        return
    
    try:
        # 1. 确保目录存在
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        
        # 2. 读取图片
        img = cv2.imread(src_path)
        if img is None:
            print(f"⚠ 无法读取图片: {src_path}")
            return
        
        # 3. 根据方法生成热力图
        if method == 'rgb':
            heatmap = HeatmapGenerator.rgb_component_heatmap(img)
        elif method == 'connectivity':
            heatmap = HeatmapGenerator.connectivity_heatmap(img)
        elif method == 'saliency':
            heatmap = HeatmapGenerator.saliency_heatmap(img)
        else:  # combined
            heatmap = HeatmapGenerator.combined_heatmap(img)
        
        # 4. 调整热力图尺寸与原图一致
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap_3ch = cv2.cvtColor(heatmap, cv2.COLOR_GRAY2BGR)
        
        # 5. 融合原图与热力图
        img_enhanced = cv2.addWeighted(
            img, Config.HEATMAP_ALPHA,
            heatmap_3ch, Config.HEATMAP_BETA,
            0
        )
        
        # 6. 缩放到目标尺寸
        img_final = cv2.resize(img_enhanced, img_size)
        
        # 7. 保存
        cv2.imwrite(dst_path, img_final)
        
    except Exception as e:
        print(f"✗ 处理图片失败 {rel_path}: {e}")


def check_if_already_processed(
    unique_paths: List[str],
    dst_root: str
) -> Tuple[List[str], int]:
    """
    检查图片是否已处理
    
    Args:
        unique_paths: 唯一图片路径列表
        dst_root: 目标根目录
        
    Returns:
        (未处理路径列表, 已处理数量)
    """
    unprocessed_paths = []
    processed_count = 0
    
    for p in unique_paths:
        dst_path = os.path.join(dst_root, p)
        if os.path.exists(dst_path):
            processed_count += 1
        else:
            unprocessed_paths.append(p)
    
    return unprocessed_paths, processed_count


def load_label_csv(label_path: str) -> List[str]:
    """
    从 CSV 文件加载图片路径列表
    
    Args:
        label_path: 标签文件路径
        
    Returns:
        唯一图片路径列表
        
    Raises:
        FileNotFoundError: 标签文件不存在
        ValueError: CSV 格式错误
    """
    try:
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"标签文件不存在: {label_path}")
        
        df = pd.read_csv(
            label_path,
            header=None,
            names=['rel_path', 'attr', 'label_code']
        )
        unique_paths = df['rel_path'].unique().tolist()
        
        return unique_paths
    
    except Exception as e:
        raise ValueError(f"加载标签文件失败: {e}")


def main() -> None:
    """主函数：执行热力图预处理流程"""
    print(f"{'='*50}")
    print(f"开始预处理数据 - 模式: {', '.join(Config.HEATMAP_TARGET_TYPES)}")
    print(f"源路径: {Config.DATA_ROOT}")
    print(f"目标尺寸: {Config.IMG_SIZE}")
    print(f"{'='*50}")
    
    try:
        # 加载图片路径
        unique_paths = load_label_csv(Config.LABEL_PATH)
        print(f"共发现 {len(unique_paths)} 张唯一图片\n")
        
        # 为每种热力图方法处理图片
        for method in Config.HEATMAP_TARGET_TYPES:
            dst_root = Config.get_heatmap_root(method)
            
            print(f"{'='*50}")
            print(f"处理模式: {method}")
            print(f"目标路径: {dst_root}")
            
            # 检查已处理的文件
            unprocessed_paths, processed_count = check_if_already_processed(
                unique_paths, dst_root
            )
            
            if processed_count > 0:
                print(f"✓ 已处理: {processed_count} 张图片")
            
            if len(unprocessed_paths) == 0:
                print(f"✓ 所有文件均已处理完成，跳过此模式\n")
                continue
            
            print(f"待处理: {len(unprocessed_paths)} 张图片\n")
            
            # 准备多进程参数
            tasks = [
                (p, Config.DATA_ROOT, dst_root, method, Config.IMG_SIZE)
                for p in unprocessed_paths
            ]
            
            # 使用多进程并行处理
            with ProcessPoolExecutor() as executor:
                list(tqdm(
                    executor.map(process_single_image, tasks),
                    total=len(tasks),
                    unit="img",
                    desc=f"处理 {method}"
                ))
            
            print(f"\n✓ 数据预处理完成: {method}")
            print(f"请修改训练代码中的 DATA_ROOT 为: {dst_root}")
            
            # 复制 Label.csv 到新目录
            dst_label_dir = os.path.join(dst_root, "Annotations")
            os.makedirs(dst_label_dir, exist_ok=True)
            shutil.copy(Config.LABEL_PATH, os.path.join(dst_label_dir, "label.csv"))
            print("✓ Label.csv 已复制到新目录\n")
    
    except Exception as e:
        print(f"\n✗ 预处理过程出错: {e}")
        raise


if __name__ == '__main__':
    main()

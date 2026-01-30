"""
设备检测和工具函数模块
功能：自动检测可用的 GPU 设备
"""
import torch


def detect_device() -> torch.device:
    """
    自动检测并返回最佳可用设备
    优先级: CUDA GPU > Apple MPS > CPU
    Returns:
        torch.device: 可用的设备
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ CUDA GPU detected: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✓ Apple MPS GPU detected")
    else:
        device = torch.device("cpu")
        print("⚠ Using CPU")
    
    return device

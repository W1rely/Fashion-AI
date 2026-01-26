#!/usr/bin/env python3
"""
Fashion AI GUI 快速启动脚本
自动检查依赖并启动 GUI
"""

import subprocess
import sys
import os

def main():
    print("=" * 60)
    print("Fashion AI GUI 启动器")
    print("=" * 60)
    
    # 检查 GUI 文件是否存在
    gui_file = os.path.join(os.path.dirname(__file__), 'gui_tkinter.py')
    if not os.path.exists(gui_file):
        print("✗ gui_tkinter.py 不存在！")
        sys.exit(1)
    
    # 检查核心依赖
    print("\n正在检查依赖...", end='', flush=True)
    required = ['torch', 'torchvision', 'PIL', 'cv2', 'numpy', 'tkinter']
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    # 输出检查结果
    if missing:
        print(f"\n\n✗ 缺少必需包: {', '.join(missing)}")
        print("  请运行: pip install torch torchvision pillow opencv-python numpy")
        sys.exit(1)
    else:
        print("\n完成！")
        print("✓ 环境就绪\n")
    
    # 启动 GUI
    print("=" * 60)
    print("启动 GUI 应用...")
    print("=" * 60 + "\n")
    
    try:
        subprocess.run([sys.executable, gui_file], cwd=os.path.dirname(__file__))
    except KeyboardInterrupt:
        print("\n\n应用已关闭")
    except Exception as e:
        print(f"\n✗ 启动失败: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()

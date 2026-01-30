import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk
import os
import numpy as np
import cv2
from threading import Thread
import io

# ==================== 模型配置 ====================
PROJECT_ROOT = "/Users/zeyuren/Desktop/Fashion-AI"
BEST_MODEL_PATH = os.path.join(PROJECT_ROOT, "saved/multitask_attention_model/best_model.pth")

TASK_CONFIG = {
    'skirt_length_labels': 6,
    'coat_length_labels': 8,
    'collar_design_labels': 5,
    'lapel_design_labels': 5,
    'neck_design_labels': 5,
    'neckline_design_labels': 10,
    'pant_length_labels': 6,
    'sleeve_length_labels': 9
}
ALL_ATTRS = list(TASK_CONFIG.keys())

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# 标签定义（英文标签）
LABEL_MAPPING = {
    'coat_length_labels': ['Invisible', 'High', 'Midi', 'Knee', 'Maxi', 'Floor Length', 'Short', 'Cropped'],
    'collar_design_labels': ['Invisible', 'Stand-up', 'Bow-tie', 'Turtle-neck', 'Peter Pan'],
    'lapel_design_labels': ['Invisible', 'Notch', 'Peak', 'Shawl', 'Other'],
    'neck_design_labels': ['Invisible', 'Scoop', 'V-shape', 'U-shape', 'Turtle-neck'],
    'neckline_design_labels': ['Invisible', 'Round', 'Square', 'Heart', 'Straight', 'Sweetheart', 'Strapless', 'Turtleneck', 'Halter', 'V-neck'],
    'pant_length_labels': ['Invisible', 'Ankle Length', 'Cropped', 'Knee Length', 'Bermuda', '7 point'],
    'skirt_length_labels': ['Invisible', 'Knee', 'Midi', 'Maxi', 'Short', 'Floor Length'],
    'sleeve_length_labels': ['Invisible', 'Long', '3/4', 'Medium', 'Sleeveless', 'Short', 'Cap', 'Strapless', 'Off-shoulder']
}

# 标签定义（中文标签）
LABEL_MAPPING_CN = {
    'coat_length_labels': [
        '无', '高腰', '标准', '长款', '超短', '膝长', '中长', '踝/及地'
    ],
    'collar_design_labels': [
        '无', '衬衫领', '彼得潘领', '清教徒领', '罗纹领'
    ],
    'lapel_design_labels': [
        '无', '缺角翻领', '无领', '披肩领', '大披肩领'
    ],
    'neck_design_labels': [
        '无', '高领', '褶皱半高领', '低高领', '垂褶领'
    ],
    'neckline_design_labels': [
        '无', '无肩带', '深V', '平直领', 'V领', '方领', '露肩', '圆领', '心形领', '单肩'
    ],
    'pant_length_labels': [
        '无', '短裤', '中裤', '七分', '九分', '长裤'
    ],
    'skirt_length_labels': [
        '无', '短裙', '膝裙', '中长裙', '踝裙', '拖地裙'
    ],
    'sleeve_length_labels': [
        '无', '无袖', '盖袖', '短袖', '肘袖', '七分袖', '手腕袖', '长袖', '超长袖'
    ]
}


# 中英对照
ATTR_CN = {
    'coat_length_labels': '外套长度',
    'collar_design_labels': '领子设计',
    'lapel_design_labels': '翻领设计',
    'neck_design_labels': '颈部设计',
    'neckline_design_labels': '领口设计',
    'pant_length_labels': '裤长',
    'skirt_length_labels': '裙长',
    'sleeve_length_labels': '袖长'
}

# ==================== 模型定义 ====================
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        self.conv.weight.data.mul_(0.01)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attn_map = self.conv(x_cat)
        return self.sigmoid(attn_map)

class MultiTaskResNetWithAttention(nn.Module):
    def __init__(self, task_config):
        super(MultiTaskResNetWithAttention, self).__init__()
        
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        
        self.spatial_attn = SpatialAttention(kernel_size=7)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        in_features = backbone.fc.in_features 
        self.heads = nn.ModuleDict()
        for task, num_class in task_config.items():
            self.heads[task] = nn.Linear(in_features, num_class)
            
    def forward(self, x, return_attn=False):
        features = self.backbone(x)
        attn_map = self.spatial_attn(features)
        
        attended_features = features + (features * attn_map)
        
        x_pooled = self.global_pool(attended_features)
        x_flat = torch.flatten(x_pooled, 1)
        
        outputs = {}
        for task, head in self.heads.items():
            outputs[task] = head(x_flat)
            
        if return_attn:
            return outputs, attn_map
        return outputs

# ==================== 推理类 ====================
class FashionPredictor:
    def __init__(self, model_path, device='cpu'):
        self.device = torch.device(device)
        self.model = MultiTaskResNetWithAttention(TASK_CONFIG).to(self.device)
        self.model_loaded = False
        
        if os.path.exists(model_path):
            # Load checkpoint robustly: support raw state_dict or dict with 'state_dict'/'model_state_dict'
            ckpt = torch.load(model_path, map_location=self.device)
            if isinstance(ckpt, dict) and ('state_dict' in ckpt or 'model_state_dict' in ckpt):
                sd = ckpt.get('state_dict', ckpt.get('model_state_dict'))
            else:
                sd = ckpt

            # If keys were saved with a "module." prefix (DataParallel), strip it
            new_sd = {}
            for k, v in sd.items():
                new_k = k
                if new_k.startswith('module.'):
                    new_k = new_k[len('module.'):]
                new_sd[new_k] = v

            # Try loading; allow missing/unexpected keys so UI doesn't crash when switching compatible models
            try:
                load_res = self.model.load_state_dict(new_sd, strict=False)
            except RuntimeError:
                # If sizes mismatch for some keys, filter to matching shapes and try again
                model_sd = self.model.state_dict()
                filtered = {k: v for k, v in new_sd.items() if k in model_sd and model_sd[k].size() == v.size()}
                load_res = self.model.load_state_dict(filtered, strict=False)

            # Optionally log missing/unexpected keys to help debugging
            try:
                missing = getattr(load_res, 'missing_keys', None)
                unexpected = getattr(load_res, 'unexpected_keys', None)
                if missing:
                    print(f"模型加载警告 - 缺失键: {missing}")
                if unexpected:
                    print(f"模型加载警告 - 多余键: {unexpected}")
            except Exception:
                pass

            self.model.eval()
            self.model_loaded = True
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD)
        ])

    def predict(self, image_path):
        """单张图像推理"""
        if not self.model_loaded:
            raise RuntimeError("模型未加载，请先加载模型文件")
        
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs, attn_map = self.model(image_tensor, return_attn=True)
            
            results = {}
            for task in ALL_ATTRS:
                logits = outputs[task]
                probs = torch.softmax(logits, dim=1)
                pred_idx = torch.argmax(probs, dim=1).item()
                confidence = probs[0, pred_idx].item()
                
                label_en = LABEL_MAPPING[task][pred_idx] if pred_idx < len(LABEL_MAPPING[task]) else f"Class_{pred_idx}"
                label_cn = LABEL_MAPPING_CN[task][pred_idx] if pred_idx < len(LABEL_MAPPING_CN[task]) else f"类别_{pred_idx}"
                
                results[task] = {
                    'label_en': label_en,
                    'label_cn': label_cn,
                    'confidence': confidence
                }
            
            # 生成热力图
            attn_map_np = attn_map.squeeze().cpu().numpy()
            attn_map_np = cv2.resize(attn_map_np, (224, 224))
            norm_attn = (attn_map_np - attn_map_np.min()) / (attn_map_np.max() - attn_map_np.min() + 1e-8)
            
            ori_img = np.array(image)  # PIL 图像是 RGB 格式
            ori_img_resized = cv2.resize(ori_img, (224, 224))
            # 转换为 BGR 格式供 OpenCV 使用
            ori_img_bgr = cv2.cvtColor(ori_img_resized, cv2.COLOR_RGB2BGR)
            heatmap = cv2.applyColorMap(np.uint8(255 * norm_attn), cv2.COLORMAP_JET)
            
            return results, {
                'original': ori_img_bgr,  # 返回 BGR 格式
                'heatmap': heatmap
            }
        except Exception as e:
            raise Exception(f"预测错误: {str(e)}")

# ==================== GUI 应用类 ====================
class FashionAIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fashion AI 服装属性识别系统")
        self.root.geometry("1200x900")
        
        # 初始化模型
        self.predictor = None
        self.model_path = BEST_MODEL_PATH
        self.init_model()
        
        # 创建 GUI
        self.create_gui()
        
        self.current_images = None
        self.batch_files = []  # 批量文件列表
        self.current_batch_index = 0  # 当前预测的批量文件索引
        self.results_history = {}  # 存储所有预测结果 {索引: 结果}
        self.images_history = {}   # 存储所有图像 {索引: 图像}
        self.view_index = 0  # 当前查看的索引
        
        # 设置拖拽
        self.setup_drag_drop()

    def init_model(self):
        """初始化模型"""
        # 检测设备
        if torch.backends.mps.is_available():
            device = 'mps'
            device_name = "Apple MPS GPU"
        elif torch.cuda.is_available():
            device = 'cuda'
            device_name = f"CUDA GPU ({torch.cuda.get_device_name(0)})"
        else:
            device = 'cpu'
            device_name = "CPU"
        
        self.device_name = device_name
        
        try:
            self.predictor = FashionPredictor(self.model_path, device=device)
            if not self.predictor.model_loaded:
                messagebox.showwarning("模型未加载", f"默认模型文件不存在:\n{self.model_path}\n\n请使用'更换模型'按钮加载模型文件后再进行预测。")
        except Exception as e:
            messagebox.showerror("初始化失败", f"模型初始化错误: {str(e)}")
            self.predictor = None

    def create_gui(self):
        """创建 GUI 界面"""
        # 顶部信息栏
        info_frame = ttk.Frame(self.root)
        info_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(info_frame, text="Fashion AI 服装属性识别系统 (改进版：热力图增强)", font=("Arial", 16, "bold")).pack(side=tk.LEFT)
        ttk.Label(info_frame, text=f"设备: {self.device_name}", font=("Arial", 10), foreground="green").pack(side=tk.RIGHT)
        
        # 文件选择栏
        file_frame = ttk.LabelFrame(self.root, text="1. 选择图像（可拖拽）", padding=10)
        file_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.file_path_var = tk.StringVar()
        file_entry_frame = ttk.Frame(file_frame)
        file_entry_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Entry(file_entry_frame, textvariable=self.file_path_var, width=60).pack(fill=tk.X, expand=True)
        self.file_count_label = ttk.Label(file_entry_frame, text="", foreground="blue")
        self.file_count_label.pack(fill=tk.X)
        
        button_sub_frame = ttk.Frame(file_frame)
        button_sub_frame.pack(side=tk.LEFT)
        ttk.Button(button_sub_frame, text="浏览", command=self.select_file).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_sub_frame, text="浏览多个", command=self.select_batch_files).pack(side=tk.LEFT, padx=5)
        
        # 按钮栏
        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(button_frame, text="预测", command=self.predict).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="清除", command=self.clear).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="更换模型", command=self.change_model).pack(side=tk.LEFT, padx=5)
        
        # 批量预测结果浏览按钮
        ttk.Label(button_frame, text="  | ").pack(side=tk.LEFT)
        ttk.Button(button_frame, text="上一张", command=self.view_prev_result).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="下一张", command=self.view_next_result).pack(side=tk.LEFT, padx=5)
        self.result_view_label = ttk.Label(button_frame, text="")
        self.result_view_label.pack(side=tk.LEFT, padx=10)
        
        ttk.Label(button_frame, text="  | ").pack(side=tk.LEFT)
        ttk.Button(button_frame, text="退出", command=self.root.quit).pack(side=tk.LEFT, padx=5)
        
        # 主内容区
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧：图像显示
        left_frame = ttk.LabelFrame(main_frame, text="图像预览（原图 | 热力图叠加）", padding=5)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.image_label = tk.Label(left_frame, background="white")
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # 右侧：结果显示
        right_frame = ttk.LabelFrame(main_frame, text="预测结果（中文对照）", padding=5)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # 创建滚动条
        scrollbar = ttk.Scrollbar(right_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.output_text = tk.Text(right_frame, height=25, width=45, yscrollcommand=scrollbar.set, font=("Courier", 10))
        self.output_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.output_text.yview)
        
        # 进度条
        self.progress = ttk.Progressbar(self.root, mode='indeterminate')
        self.progress.pack(fill=tk.X, padx=10, pady=5)

    def select_file(self):
        """选择文件"""
        file_path = filedialog.askopenfilename(
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        if file_path:
            self.file_path_var.set(file_path)

    def predict(self):
        file_path = self.file_path_var.get()
        
        if not file_path:
            messagebox.showwarning("警告", "请先选择图像文件！")
            return
        
        if not os.path.exists(file_path):
            messagebox.showerror("错误", "文件不存在！")
            return
        
        if not self.predictor or not self.predictor.model_loaded:
            messagebox.showerror("错误", "模型未加载！请先使用'更换模型'按钮加载模型文件。")
            return
        
        # 在后台线程中执行预测，避免冻结 GUI
        Thread(target=self._predict_thread, args=(file_path,), daemon=True).start()

    def _predict_thread(self, file_path):
        """预测线程"""
        self.progress.start()
        self.output_text.delete(1.0, tk.END)
        self.output_text.insert(tk.END, "正在处理中...\n")
        
        try:
            results, images = self.predictor.predict(file_path)
            
            # 更新输出文本 - 添加中文对照
            self.output_text.delete(1.0, tk.END)
            output_text = "=" * 50 + "\n预测结果\n" + "=" * 50 + "\n\n"
            
            for task, result in results.items():
                task_cn = ATTR_CN.get(task, task)
                output_text += f"【{task_cn}】\n"
                output_text += f"  中文: {result['label_cn']}\n"
                output_text += f"  英文: {result['label_en']}\n"
                output_text += f"  置信度: {result['confidence']:.2%}\n"
                output_text += "-" * 50 + "\n\n"
            
            self.output_text.insert(tk.END, output_text)
            
            # 保存图像用于显示
            self.current_images = images
            self.display_image()
            
        except Exception as e:
            messagebox.showerror("预测失败", str(e))
            self.output_text.delete(1.0, tk.END)
            self.output_text.insert(tk.END, f"错误: {str(e)}")
        finally:
            self.progress.stop()

    def display_image(self):
        """显示图像（原图和热力图叠加对比）"""
        if not self.current_images:
            return
        
        # 获取原始图像和热力图
        original = self.current_images['original']
        heatmap = self.current_images['heatmap']
        
        # 创建热力图叠加效果（原图+热力图混合）
        overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
        
        # 转换为 RGB（OpenCV 默认是 BGR）
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        
        # 水平拼接：原图 | 热力图叠加
        combined = np.hstack([original_rgb, overlay_rgb])
        
        # 转换为 PIL 图像
        pil_image = Image.fromarray(combined)
        pil_image.thumbnail((800, 400), Image.Resampling.LANCZOS)
        
        photo = ImageTk.PhotoImage(pil_image)
        self.image_label.config(image=photo)
        self.image_label.image = photo

    def clear(self):
        """清除"""
        self.file_path_var.set("")
        self.output_text.delete(1.0, tk.END)
        self.image_label.config(image='')
        self.image_label.image = None
        self.current_images = None
        self.batch_files = []
        self.current_batch_index = 0
        self.results_history = {}
        self.images_history = {}
        self.view_index = 0
        self.file_count_label.config(text="")
        self.result_view_label.config(text="")

    def change_model(self):
        """更换模型"""
        file_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[("PyTorch 模型", "*.pth"), ("所有文件", "*.*")],
            initialdir=os.path.dirname(self.model_path)
        )
        
        if file_path and os.path.exists(file_path):
            try:
                self.model_path = file_path
                self.init_model()
                self.clear()
                messagebox.showinfo("成功", f"模型已切换为:\n{os.path.basename(file_path)}")
            except Exception as e:
                messagebox.showerror("加载失败", f"无法加载新模型: {str(e)}")
                # 恢复原模型
                self.model_path = BEST_MODEL_PATH
                self.init_model()

    def setup_drag_drop(self):
        """设置拖拽功能"""
        # 绑定拖拽事件到图像标签
        self.image_label.bind('<Button-1>', self._on_drag_start)
        self.root.bind('<Control-v>', self._on_paste)
        
        # 尝试使用原生拖拽
        try:
            self.image_label.drop_target_register()
            self.image_label.dnd_bind('<<Drop>>', self._on_drop)
        except:
            # 如果原生拖拽不可用，只使用粘贴功能
            pass

    def _on_drop(self, event):
        """处理拖拽事件"""
        try:
            files = event.data.split('\n')
            # 过滤有效的图像文件
            image_files = []
            for f in files:
                f = f.strip().strip('{}').strip()
                if os.path.isfile(f) and f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    image_files.append(f)
            
            if image_files:
                if len(image_files) == 1:
                    self.file_path_var.set(image_files[0])
                    self.predict()
                else:
                    self.batch_files = image_files
                    self.current_batch_index = 0
                    self._update_batch_display()
                    self.predict_batch()
        except Exception as e:
            print(f"拖拽处理错误: {e}")

    def _on_drag_start(self, event):
        """处理拖拽开始"""
        pass

    def _on_paste(self, event):
        """处理粘贴事件（Ctrl+V）"""
        try:
            clipboard = self.root.clipboard_get()
            # 检查是否是文件路径
            if os.path.isfile(clipboard) and clipboard.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                self.file_path_var.set(clipboard)
                self.predict()
        except:
            pass

    def select_batch_files(self):
        """选择多个文件批量预测"""
        file_paths = filedialog.askopenfilenames(
            title="选择多个图像文件",
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        if file_paths:
            self.batch_files = list(file_paths)
            self.current_batch_index = 0
            self._update_batch_display()
            self.predict_batch()

    def _update_batch_display(self):
        """更新批量文件显示"""
        if self.batch_files:
            count_text = f"已加载 {len(self.batch_files)} 个文件，当前: {self.current_batch_index + 1}/{len(self.batch_files)}"
            self.file_count_label.config(text=count_text)
            self.file_path_var.set(self.batch_files[self.current_batch_index])
        else:
            self.file_count_label.config(text="")

    def predict_batch(self):
        """批量预测"""
        if not self.batch_files:
            messagebox.showwarning("警告", "请先选择图像文件！")
            return
        
        if not self.predictor or not self.predictor.model_loaded:
            messagebox.showerror("错误", "模型未加载！请先使用'更换模型'按钮加载模型文件。")
            return
        
        file_path = self.batch_files[self.current_batch_index]
        if not os.path.exists(file_path):
            messagebox.showerror("错误", f"文件不存在: {file_path}")
            return
        
        # 在后台线程中执行预测
        Thread(target=self._predict_batch_thread, args=(file_path,), daemon=True).start()

    def _predict_batch_thread(self, file_path):
        """批量预测线程"""
        self.progress.start()
        self.output_text.delete(1.0, tk.END)
        self.output_text.insert(tk.END, f"正在处理: {os.path.basename(file_path)}\n")
        
        try:
            results, images = self.predictor.predict(file_path)
            
            # 保存到历史记录
            current_idx = self.current_batch_index
            self.results_history[current_idx] = results
            self.images_history[current_idx] = images
            
            # 更新输出文本
            self.output_text.delete(1.0, tk.END)
            output_text = f"文件 [{self.current_batch_index + 1}/{len(self.batch_files)}]: {os.path.basename(file_path)}\n"
            output_text += "=" * 50 + "\n预测结果\n" + "=" * 50 + "\n\n"
            
            for task, result in results.items():
                task_cn = ATTR_CN.get(task, task)
                output_text += f"【{task_cn}】\n"
                output_text += f"  中文: {result['label_cn']}\n"
                output_text += f"  英文: {result['label_en']}\n"
                output_text += f"  置信度: {result['confidence']:.2%}\n"
                output_text += "-" * 50 + "\n\n"
            
            self.output_text.insert(tk.END, output_text)
            
            # 保存图像用于显示
            self.current_images = images
            self.view_index = current_idx
            self.display_image()
            self._update_view_label()
            
            # 进度条显示
            progress_text = f"\n[已完成] {self.current_batch_index + 1}/{len(self.batch_files)}"
            self.output_text.insert(tk.END, progress_text)
            
        except Exception as e:
            messagebox.showerror("预测失败", str(e))
            self.output_text.delete(1.0, tk.END)
            self.output_text.insert(tk.END, f"错误: {str(e)}")
        finally:
            self.progress.stop()
            
            # 自动进入下一张
            if self.current_batch_index < len(self.batch_files) - 1:
                self.current_batch_index += 1
                self._update_batch_display()
                # 延迟继续预测
                self.root.after(500, self.predict_batch)

    def view_prev_result(self):
        """查看前一张预测结果"""
        if not self.results_history:
            messagebox.showwarning("警告", "还没有预测结果！")
            return
        
        if self.view_index > 0:
            self.view_index -= 1
            self._display_history_result()
        else:
            messagebox.showinfo("提示", "已是第一张")

    def view_next_result(self):
        """查看后一张预测结果"""
        if not self.results_history:
            messagebox.showwarning("警告", "还没有预测结果！")
            return
        
        max_idx = max(self.results_history.keys()) if self.results_history else 0
        if self.view_index < max_idx:
            self.view_index += 1
            self._display_history_result()
        else:
            messagebox.showinfo("提示", "已是最后一张")

    def _display_history_result(self):
        """显示历史预测结果"""
        if self.view_index not in self.results_history:
            return
        
        results = self.results_history[self.view_index]
        images = self.images_history[self.view_index]
        
        # 更新输出文本
        self.output_text.delete(1.0, tk.END)
        file_name = os.path.basename(self.batch_files[self.view_index]) if self.view_index < len(self.batch_files) else "未知文件"
        output_text = f"文件 [{self.view_index + 1}/{len(self.results_history)}]: {file_name}\n"
        output_text += "=" * 50 + "\n预测结果\n" + "=" * 50 + "\n\n"
        
        for task, result in results.items():
            task_cn = ATTR_CN.get(task, task)
            output_text += f"【{task_cn}】\n"
            output_text += f"  中文: {result['label_cn']}\n"
            output_text += f"  英文: {result['label_en']}\n"
            output_text += f"  置信度: {result['confidence']:.2%}\n"
            output_text += "-" * 50 + "\n\n"
        
        self.output_text.insert(tk.END, output_text)
        
        # 显示图像
        self.current_images = images
        self.display_image()
        self._update_view_label()

    def _update_view_label(self):
        """更新浏览标签"""
        if self.results_history:
            label_text = f"浏览: {self.view_index + 1}/{len(self.results_history)}"
            self.result_view_label.config(text=label_text)

# ==================== 主程序 ====================
if __name__ == '__main__':
    root = tk.Tk()
    app = FashionAIApp(root)
    root.mainloop()

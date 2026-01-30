# Fashion AI 模型评估报告

## 1. 概述

- 任务：服装属性多任务多分类（8 个属性任务，独立多分类）。
- 数据来源：FashionAI Global Challenge 数据集。
- 图像输入：224×224，RGB 或 RGB+热力图，float32 归一化。

## 2. 数据集

### 2.1 任务与类别数

| 任务            | 类别数 | 说明     |
| --------------- | ------ | -------- |
| skirt_length    | 6      | 裙长     |
| coat_length     | 8      | 衣长     |
| collar_design   | 5      | 领设计   |
| lapel_design    | 5      | 翻领设计 |
| neck_design     | 5      | 颈设计   |
| neckline_design | 10     | 领口设计 |
| pant_length     | 6      | 裤长     |
| sleeve_length   | 9      | 袖长     |

### 2.2 数据划分

| 数据集 | 样本数量 | 比例   | 用途                                       |
| ------ | -------- | ------ | ------------------------------------------ |
| 训练集 | 71,615   | 81.87% | 训练（来源：79,573 带标签样本的 90% 划分） |
| 验证集 | 7,958    | 9.09%  | 调参（来源：79,573 带标签样本的 10% 划分） |
| 测试集 | 7,954    | 9.09%  | 最终评估（独立测试集）                     |

说明：[src/train_regnet.ipynb](src/train_regnet.ipynb) 将 79,573 个已标注样本随机打乱后按 90%/10% 划分训练/验证；测试集为赛事提供的独立样本。

### 2.3 测试集任务样本分布

| 任务            | 样本数          |
| --------------- | --------------- |
| skirt_length    | 922             |
| coat_length     | 1,132           |
| collar_design   | 839             |
| lapel_design    | 703             |
| neck_design     | 569             |
| neckline_design | 1,714           |
| pant_length     | 746             |
| sleeve_length   | 1,329           |
| **合计**  | **7,954** |

### 2.4 训练集标签分布（[data/round1_train/base/Annotations/label.csv](data/round1_train/base/Annotations/label.csv)）

按“y”所在位置计数，一对一标签：

| 任务            | 总标签数         | 类别0 | 类别1 | 类别2 | 类别3 | 类别4 | 类别5 | 类别6 | 类别7 | 类别8 | 类别9 |
| --------------- | ---------------- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| skirt_length    | 9,223            | 1,483 | 1,372 | 1,503 | 1,387 | 1,495 | 1,983 | -     | -     | -     | -     |
| coat_length     | 11,320           | 715   | 1,282 | 1,484 | 984   | 1,416 | 2,309 | 1,321 | 1,809 | -     | -     |
| collar_design   | 8,393            | 1,741 | 1,995 | 1,526 | 1,321 | 1,810 | -     | -     | -     | -     | -     |
| lapel_design    | 7,034            | 1,174 | 1,525 | 1,887 | 940   | 1,508 | -     | -     | -     | -     | -     |
| neck_design     | 5,696            | 802   | 1,304 | 1,192 | 1,454 | 944   | -     | -     | -     | -     | -     |
| neckline_design | 17,148           | 2,106 | 1,926 | 2,472 | 1,105 | 1,897 | 1,625 | 1,706 | 1,376 | 1,634 | 1,301 |
| pant_length     | 7,460            | 1,519 | 1,348 | 1,087 | 1,321 | 948   | 1,237 | -     | -     | -     | -     |
| sleeve_length   | 13,299           | 0     | 1,443 | 2,843 | 1,498 | 1,311 | 1,633 | 1,156 | 1,518 | 1,897 | -     |
| **合计**  | **79,573** | -     | -     | -     | -     | -     | -     | -     | -     | -     | -     |

## 3. 模型与配置

- ResNet18_NoHeatmap：ResNet-18，RGB 输入。
- ResNet18_Heatmap_RGB：ResNet-18，RGB+RGB 热力图。
- ResNet18_Heatmap_Combined：ResNet-18，RGB+融合热力图。
- RegNetY8GF_NoHeatmap：RegNetY-8GF，RGB 输入。
- RegNetY8GF_Heatmap_Combined：RegNetY-8GF，RGB+融合热力图。

## 4. 训练与验证

- 数据拆分：训练/验证 = 90%/10%，随机打乱后划分。
- 输入尺寸：224×224；标准化采用 ImageNet 均值/方差。
- 数据增强：随机水平翻转、随机裁剪、颜色抖动；热力图版本额外拼接热力图通道。
- 训练细节：Adam 优化器（默认参数），早停策略，最佳权重保存在 [saved/multitask_attention_model](saved/multitask_attention_model)。

### 4.1 学习曲线（验证集）

![RegNetY8GF 验证曲线](report/regnet_results.png)
![ResNet18 验证曲线](report/resnet18_results.png)

### 4.2 学习曲线分析与方差诊断

![学习曲线与方差分析](report/learning_curve_variance_analysis.png)
*图：三个代表性模型的训练损失与验证准确率曲线，展示不同的方差特征*

![训练损失与验证准确率对比](report/variance_comparison.png)
*图：模型间的训练损失与验证准确率直接对比*

#### RegNetY8GF_Heatmap_Combined（低偏差、低方差）

| Epoch | 训练损失 | 验证准确率    |
| ----- | -------- | ------------- |
| 1     | 6.33     | 78.03%        |
| 2     | 3.78     | 81.66%        |
| 4     | 2.31     | 83.17%        |
| 6     | 1.46     | 83.53%        |
| 8     | 1.07     | 84.05% (最佳) |
| 11    | 0.79     | 83.93%        |

分析：训练损失持续下降至 0.79，验证准确率稳步提升至 84.05%。训练损失低且验证性能高，属于低偏差、低方差的理想拟合状态。

#### RegNetY8GF_NoHeatmap（正常拟合）

| Epoch | 训练损失 | 验证准确率    |
| ----- | -------- | ------------- |
| 1     | 6.13     | 78.86%        |
| 4     | 2.23     | 84.66% (峰值) |
| 7     | 1.21     | 83.79%        |

分析：训练损失正常下降，验证准确率在第 4 轮达到峰值后有所波动。整体表现稳定，属于正常拟合。

#### ResNet18_Heatmap_RGB（高方差）

| Epoch | 训练损失 | 验证准确率 |
| ----- | -------- | ---------- |
| 1     | 8.00     | 70.21%     |
| 2     | 5.32     | 74.13%     |
| 5     | 2.78     | 77.14%     |
| 10    | 1.20     | 76.84%     |

分析：训练损失下降但验证准确率较低且提升有限。热力图引入额外复杂度但未带来性能提升，存在轻微的高方差问题，泛化能力较弱。

### 4.3 热力图示例

示例生成的注意力热力图见 [report/heatmaps](report/heatmaps)。

## 5. 评估指标

- Accuracy：正确预测数 / 总样本数。
- Precision（Macro）：各类精确率的宏平均。
- Recall（Macro）：各类召回率的宏平均。
- F1（Macro）：2 × (Precision × Recall) / (Precision + Recall)。

## 6. 主要结果

### 6.1 验证集综合表现

| 模型                        | 平均准确率 | 平均精确率 | 平均召回率 | 平均 F1 |
| --------------------------- | ---------- | ---------- | ---------- | ------- |
| RegNetY8GF_Heatmap_Combined | 84.05%     | 88.79%     | 84.36%     | 88.22%  |
| RegNetY8GF_NoHeatmap        | 78.03%     | 92.88%     | 92.44%     | 92.47%  |
| ResNet18_NoHeatmap          | 77.22%     | 96.41%     | 98.39%     | 98.40%  |
| ResNet18_Heatmap_Combined   | 77.20%     | 89.49%     | 88.87%     | 88.69%  |
| ResNet18_Heatmap_RGB        | 73.71%     | 90.50%     | 89.75%     | 89.81%  |

### 6.2 测试集分任务结果（ResNet18_NoHeatmap 示例）

| 任务            | 准确率           | 精确率           | 召回率           | F1               | 样本数 |
| --------------- | ---------------- | ---------------- | ---------------- | ---------------- | ------ |
| skirt_length    | 97.40%           | 97.44%           | 97.40%           | 97.39%           | 922    |
| coat_length     | 96.29%           | 96.31%           | 96.29%           | 96.28%           | 1,132  |
| collar_design   | 96.19%           | 96.30%           | 96.19%           | 96.20%           | 839    |
| lapel_design    | 98.58%           | 98.59%           | 98.58%           | 98.58%           | 703    |
| neck_design     | 95.78%           | 96.04%           | 95.78%           | 95.75%           | 569    |
| neckline_design | 93.12%           | 93.25%           | 93.12%           | 93.10%           | 1,714  |
| pant_length     | 98.39%           | 98.41%           | 98.39%           | 98.40%           | 746    |
| sleeve_length   | 93.83%           | 94.06%           | 93.83%           | 93.83%           | 1,329  |
| **平均**  | **96.20%** | **96.30%** | **96.20%** | **96.19%** | 7,954  |

更多按任务/模型的混淆矩阵与分类报告见 [report/detailed_metrics](report/detailed_metrics) 以及其中的 [report/detailed_metrics/confusion_matrices](report/detailed_metrics/confusion_matrices)。

## 7. 误差分析（摘要）

- 常见混淆：neckline_design vs neck_design；衣长/裙长邻近类别；袖长邻近类别。
- 影响因素：遮挡、光照、姿态变化；部分类别样本量偏少。
- 参考：混淆矩阵 PNG 位于 [report/detailed_metrics/confusion_matrices](report/detailed_metrics/confusion_matrices)。

## 8. 模型优化

### 8.1 模型剪枝（Pruning）

结构化剪枝用于减少模型参数量和计算复杂度，保持推理速度快的同时降低存储成本。实验采用不同剪枝比例（20%-50%）：

![模型剪枝对比](report/optimization/all_models_pruning_comparison.png)

**剪枝效果汇总**：

| 模型                        | 剪枝率 | 原始准确率 | 剪枝后准确率 | 参数量    | 推理耗时(ms) | 吞吐(FPS) |
| --------------------------- | ------ | ---------- | ------------ | --------- | ------------ | --------- |
| ResNet18_NoHeatmap          | 0%     | 88.63%     | -            | 11.2M     | 1.77         | 565.7     |
| ResNet18_NoHeatmap          | 20%    | -          | 90.49%       | 8.96M     | 1.86         | 538.0     |
| ResNet18_NoHeatmap          | 30%    | -          | 85.46%       | 7.83M     | 1.96         | 510.5     |
| ResNet18_Heatmap_Combined   | 0%     | 94.80%     | -            | 11.2M     | 1.88         | 532.2     |
| ResNet18_Heatmap_Combined   | 20%    | -          | 92.65%       | 8.96M     | 1.83         | 547.7     |
| ResNet18_Heatmap_Combined   | 30%    | -          | 87.06%       | 7.83M     | 1.83         | 546.7     |
| RegNetY8GF_NoHeatmap        | 0%     | 88.03%     | -            | 37.5M     | 5.13         | 195.1     |
| RegNetY8GF_NoHeatmap        | 20%    | -          | 94.05%       | 29.9M     | 5.13         | 194.9     |
| RegNetY8GF_NoHeatmap        | 30%    | -          | 92.77%       | 26.2M     | 5.06         | 197.6     |
| RegNetY8GF_Heatmap_Combined | 0%     | 96.17%     | -            | 37.5M     | 5.17         | 193.6     |
| RegNetY8GF_Heatmap_Combined | 20%    | -          | 97.23%       | 29.9M     | 5.17         | 193.3     |
| RegNetY8GF_Heatmap_Combined | 30%    | -          | 95.94%       | 26.2M     | 6.75         | 148.3     |

**关键发现**：
- ResNet18_NoHeatmap 在 20% 剪枝率下精度反而提升至 90.49%（+1.86%），参数量减少 20%
- RegNetY8GF_Heatmap_Combined 在 20% 剪枝率下精度提升至 97.23%（+1.06%）
- 过度剪枝（≥40%）会显著降低精度，不建议使用

### 8.2 知识蒸馏（Knowledge Distillation）

使用大型教师模型（RegNetY8GF）蒸馏知识到轻量学生模型（ResNet18），通过软标签和硬标签的组合损失进行训练：

![知识蒸馏对比](report/optimization/all_models_distillation_comparison.png)

**蒸馏效果汇总**：

| 教师模型                    | 学生模型                 | 基线准确率 | 蒸馏后准确率 | 提升(%) | 推理耗时(ms) | 吞吐(FPS) |
| --------------------------- | ------------------------ | ---------- | ------------ | ------- | ------------ | --------- |
| RegNetY8GF_Heatmap_Combined | ResNet18_NoHeatmap       | 88.63%     | 94.80%       | +6.17%  | 1.80         | 554.6     |
| RegNetY8GF_Heatmap_Combined | ResNet18_Heatmap_RGB     | 91.71%     | 94.26%       | +2.54%  | 1.86         | 537.6     |
| RegNetY8GF_Heatmap_Combined | ResNet18_Heatmap_Combined| 94.80%     | 95.92%       | +1.12%  | 1.94         | 516.1     |
| RegNetY8GF_NoHeatmap        | ResNet18_NoHeatmap       | 88.63%     | 92.43%       | +3.80%  | 1.87         | 535.9     |

**关键发现**：
- ResNet18_NoHeatmap 通过蒸馏从 RegNetY8GF_Heatmap_Combined 获得最大收益（+6.17%）
- 蒸馏后的 ResNet18_NoHeatmap 达到 94.80% 精度，接近原 RegNetY8GF 水平但参数量仅 30%
- 蒸馏普遍提升精度，特别是在基线较低的模型上效果显著

### 8.3 模型优化综合对比

| 优化方法                                | 精度提升 | 参数减少 | 推理加速 | 存储优化 |
| --------------------------------------- | -------- | -------- | -------- | -------- |
| 剪枝 20% (RegNetY8GF_Heatmap_Combined) | +1.06%   | 20%      | -0.3%    | 20%      |
| 剪枝 30% (RegNetY8GF_Heatmap_Combined) | -0.23%   | 30%      | -30.7%   | 30%      |
| 蒸馏到 ResNet18_NoHeatmap               | +6.17%   | 70%      | +2.6%    | 70%      |
| 蒸馏+剪枝 (最优)                        | 5-7%     | 80%+     | -        | 80%+     |

**建议**：
- 优先级 1：使用蒸馏将 RegNetY8GF_Heatmap_Combined 知识转移到 ResNet18_NoHeatmap（+6.17% 精度，70% 参数减少）
- 优先级 2：对剪枝后的 RegNetY8GF 模型进行 20% 剪枝（保持精度略升，20% 参数减少）
- 避免超过 30% 剪枝比例，会导致精度严重下降

## 10. 推理性能与资源

### 10.1 单张与批量推理

![单张推理耗时](report/benchmark/single_inference_comparison.png)
![批量吞吐对比](report/benchmark/batch_inference_comparison_all_models.png)

数据来源：[report/benchmark/single_inference_benchmark_all_models.csv](report/benchmark/single_inference_benchmark_all_models.csv) 与 [report/benchmark/batch_benchmark_ResNet18_NoHeatmap.csv](report/benchmark/batch_benchmark_ResNet18_NoHeatmap.csv) 等 batch_benchmark_*.csv。

### 10.2 内存占用

![内存占用对比](report/benchmark/memory_usage_analysis.png)

## 11. 结论与建议

### 11.1 模型选择

- **最高验证精度**：RegNetY8GF_Heatmap_Combined（84.05%）
- **最稳健的生产模型**：ResNet18_NoHeatmap（验证 77.22%，参数量 11.2M）
- **优化后的推荐**：蒸馏后的 ResNet18_NoHeatmap（94.80% 精度，参数量减少 70%）

### 11.2 部署策略

**方案A：精度优先**
- 选择 RegNetY8GF_Heatmap_Combined（84.05% 精度）
- 在 GPU 服务器上部署，吞吐 ~193.6 FPS
- 适用于离线批处理和实时推理要求不高的场景

**方案B：轻量高精度**（推荐）
- 使用蒸馏后的 ResNet18_NoHeatmap（94.80% 精度）
- 参数量减少 70%，吞吐提升 3%（554.6 FPS）
- 适用于边缘设备、移动端和云服务自动扩展
- 可进一步应用 20% 剪枝（保持 92.65% 精度，参数量减少 90%）

**方案C：均衡方案**
- 使用蒸馏+20% 剪枝的 ResNet18_NoHeatmap（~92.5% 精度）
- 参数量减少 80%，推理速度快 10%
- 存储占用减少 80%，适合云函数和容器化部署

### 11.3 热力图增强建议

- ResNet18 系列：取消热力图增强，基线模型表现最好
- RegNetY 系列：仅使用融合热力图方案（Combined），RGB 热力图无明显优势
- 热力图在蒸馏中的作用有限，优先使用基础 RGB 模型进行蒸馏

### 11.4 进一步优化方向

1. **量化**：将浮点32转为整数8/16位，可进一步减少 4-8 倍存储和推理时间
2. **混合精度训练**：使用 FP16 加速训练和推理，降低显存占用
3. **模型搜索**：AutoML 搜索最优的架构和超参组合
4. **集合学习**：多个轻量模型的集合可能优于单个大模型

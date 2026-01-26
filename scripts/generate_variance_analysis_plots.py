#!/usr/bin/env python3
"""
生成高方差/低方差分析的学习曲线可视化
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 读取数据
regnet_combined = pd.read_csv('report/RegNetY8GF_Heatmap_Combined_epoch_results.csv')
regnet_no = pd.read_csv('report/RegNetY8GF_NoHeatmap_epoch_results.csv')
resnet_rgb = pd.read_csv('report/ResNet18_Heatmap_RGB_epoch_results.csv')

# 创建图表
fig, axes = plt.subplots(3, 2, figsize=(14, 12))
fig.suptitle('学习曲线与方差分析', fontsize=16, fontweight='bold')

# 1. RegNetY8GF_Heatmap_Combined (低偏差、低方差)
ax1, ax2 = axes[0]
ax1.plot(regnet_combined['Epoch'], regnet_combined['Train_Loss'], 'b-o', linewidth=2, markersize=6)
ax1.set_xlabel('Epoch', fontsize=11)
ax1.set_ylabel('训练损失', fontsize=11)
ax1.set_title('RegNetY8GF_Heatmap_Combined - 训练损失', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.text(0.5, 0.95, '低偏差（训练损失持续下降至0.79）', 
         transform=ax1.transAxes, ha='center', va='top',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

ax2.plot(regnet_combined['Epoch'], regnet_combined['Avg_Val_Acc'], 'r-s', linewidth=2, markersize=6)
ax2.set_xlabel('Epoch', fontsize=11)
ax2.set_ylabel('验证准确率 (%)', fontsize=11)
ax2.set_title('RegNetY8GF_Heatmap_Combined - 验证准确率', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.axhline(y=84.05, color='g', linestyle='--', linewidth=1.5, label='最佳: 84.05%')
ax2.legend()
ax2.text(0.5, 0.05, '低方差（验证性能稳定提升至84.05%）', 
         transform=ax2.transAxes, ha='center', va='bottom',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

# 2. RegNetY8GF_NoHeatmap (正常拟合)
ax3, ax4 = axes[1]
ax3.plot(regnet_no['Epoch'], regnet_no['Train_Loss'], 'b-o', linewidth=2, markersize=6)
ax3.set_xlabel('Epoch', fontsize=11)
ax3.set_ylabel('训练损失', fontsize=11)
ax3.set_title('RegNetY8GF_NoHeatmap - 训练损失', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.text(0.5, 0.95, '低偏差（训练损失正常下降）', 
         transform=ax3.transAxes, ha='center', va='top',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

ax4.plot(regnet_no['Epoch'], regnet_no['Avg_Val_Acc'], 'r-s', linewidth=2, markersize=6)
ax4.set_xlabel('Epoch', fontsize=11)
ax4.set_ylabel('验证准确率 (%)', fontsize=11)
ax4.set_title('RegNetY8GF_NoHeatmap - 验证准确率', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.axhline(y=84.66, color='g', linestyle='--', linewidth=1.5, label='峰值: 84.66%')
ax4.legend()
ax4.text(0.5, 0.05, '正常方差（验证性能有波动但整体稳定）', 
         transform=ax4.transAxes, ha='center', va='bottom',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

# 3. ResNet18_Heatmap_RGB (高方差)
ax5, ax6 = axes[2]
ax5.plot(resnet_rgb['Epoch'], resnet_rgb['Train_Loss'], 'b-o', linewidth=2, markersize=6)
ax5.set_xlabel('Epoch', fontsize=11)
ax5.set_ylabel('训练损失', fontsize=11)
ax5.set_title('ResNet18_Heatmap_RGB - 训练损失', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3)
ax5.text(0.5, 0.95, '偏差正常（训练损失下降）', 
         transform=ax5.transAxes, ha='center', va='top',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))

ax6.plot(resnet_rgb['Epoch'], resnet_rgb['Avg_Val_Acc'], 'r-s', linewidth=2, markersize=6)
ax6.set_xlabel('Epoch', fontsize=11)
ax6.set_ylabel('验证准确率 (%)', fontsize=11)
ax6.set_title('ResNet18_Heatmap_RGB - 验证准确率', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3)
ax6.axhline(y=77.31, color='orange', linestyle='--', linewidth=1.5, label='峰值: 77.31%')
ax6.legend()
ax6.text(0.5, 0.05, '高方差（验证性能低且提升有限）', 
         transform=ax6.transAxes, ha='center', va='bottom',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))

plt.tight_layout()
plt.savefig('report/learning_curve_variance_analysis.png', dpi=300, bbox_inches='tight')
print("✓ 已生成: report/learning_curve_variance_analysis.png")

# 生成对比图
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle('训练损失 vs 验证准确率对比', fontsize=16, fontweight='bold')

# 训练损失对比
ax_loss = axes2[0]
ax_loss.plot(regnet_combined['Epoch'], regnet_combined['Train_Loss'], 
             'g-o', linewidth=2, markersize=6, label='RegNetY8GF_Heatmap_Combined (低方差)')
ax_loss.plot(regnet_no['Epoch'][:7], regnet_no['Train_Loss'][:7], 
             'b-s', linewidth=2, markersize=6, label='RegNetY8GF_NoHeatmap (正常)')
ax_loss.plot(resnet_rgb['Epoch'], resnet_rgb['Train_Loss'], 
             'r-^', linewidth=2, markersize=6, label='ResNet18_Heatmap_RGB (高方差)')
ax_loss.set_xlabel('Epoch', fontsize=12)
ax_loss.set_ylabel('训练损失', fontsize=12)
ax_loss.set_title('训练损失曲线对比', fontsize=13, fontweight='bold')
ax_loss.legend(fontsize=10)
ax_loss.grid(True, alpha=0.3)

# 验证准确率对比
ax_acc = axes2[1]
ax_acc.plot(regnet_combined['Epoch'], regnet_combined['Avg_Val_Acc'], 
            'g-o', linewidth=2, markersize=6, label='RegNetY8GF_Heatmap_Combined (低方差)')
ax_acc.plot(regnet_no['Epoch'][:7], regnet_no['Avg_Val_Acc'][:7], 
            'b-s', linewidth=2, markersize=6, label='RegNetY8GF_NoHeatmap (正常)')
ax_acc.plot(resnet_rgb['Epoch'], resnet_rgb['Avg_Val_Acc'], 
            'r-^', linewidth=2, markersize=6, label='ResNet18_Heatmap_RGB (高方差)')
ax_acc.set_xlabel('Epoch', fontsize=12)
ax_acc.set_ylabel('验证准确率 (%)', fontsize=12)
ax_acc.set_title('验证准确率曲线对比', fontsize=13, fontweight='bold')
ax_acc.legend(fontsize=10)
ax_acc.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('report/variance_comparison.png', dpi=300, bbox_inches='tight')
print("✓ 已生成: report/variance_comparison.png")

print("\n学习曲线可视化生成完成！")

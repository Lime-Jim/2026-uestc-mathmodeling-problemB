"""
玩家聚类可视化 - 用于论文图3-1
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 设置中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("玩家聚类可视化")
print("="*60)

# 读取特征表
feature = pd.read_csv("05_玩家特征宽表 (1).csv")

# 选择聚类特征
cluster_cols = ['登录天数', '总付费金额_y', '总资源消耗']
X = feature[cluster_cols].copy()
X = X.fillna(0)

# 对数变换
X['总付费金额_y'] = np.log1p(X['总付费金额_y'])
X['总资源消耗'] = np.log1p(X['总资源消耗'])

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means聚类
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
feature['聚类'] = kmeans.fit_predict(X_scaled)

# 根据付费金额排序重新标记
pay_by_cluster = feature.groupby('聚类')['总付费金额_y'].mean().sort_values(ascending=False)
cluster_names = {
    pay_by_cluster.index[0]: '重氪大佬',
    pay_by_cluster.index[1]: '中氪战力党', 
    pay_by_cluster.index[2]: '活跃微氪党',
    pay_by_cluster.index[3]: '零氪休闲党'
}
feature['聚类名称'] = feature['聚类'].map(cluster_names)

# 颜色映射
colors = {
    '重氪大佬': '#e74c3c',   # 红色
    '中氪战力党': '#e67e22',  # 橙色
    '活跃微氪党': '#3498db',  # 蓝色
    '零氪休闲党': '#2ecc71'   # 绿色
}

# ==================== 创建图表 ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 图1：登录天数 vs 付费金额（散点图）
ax1 = axes[0, 0]
for name in feature['聚类名称'].unique():
    subset = feature[feature['聚类名称'] == name]
    ax1.scatter(subset['登录天数'], np.log1p(subset['总付费金额_y']), 
                alpha=0.6, s=30, label=name, color=colors[name])
ax1.set_xlabel('登录天数', fontsize=12)
ax1.set_ylabel('log(付费金额+1)', fontsize=12)
ax1.set_title('(a) 登录天数 vs 付费金额', fontsize=14)
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)

# 图2：登录天数 vs 资源消耗（散点图）
ax2 = axes[0, 1]
for name in feature['聚类名称'].unique():
    subset = feature[feature['聚类名称'] == name]
    ax2.scatter(subset['登录天数'], np.log1p(subset['总资源消耗']), 
                alpha=0.6, s=30, label=name, color=colors[name])
ax2.set_xlabel('登录天数', fontsize=12)
ax2.set_ylabel('log(资源消耗+1)', fontsize=12)
ax2.set_title('(b) 登录天数 vs 资源消耗', fontsize=14)
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

# 图3：聚类分布饼图
ax3 = axes[1, 0]
cluster_counts = feature['聚类名称'].value_counts()
wedges, texts, autotexts = ax3.pie(cluster_counts.values, 
                                    labels=cluster_counts.index,
                                    autopct='%1.1f%%',
                                    colors=[colors[name] for name in cluster_counts.index],
                                    explode=(0, 0, 0, 0.05))
ax3.set_title('(c) 玩家聚类分布', fontsize=14)

# 图4：各聚类特征雷达图
ax4 = axes[1, 1]
# 准备雷达图数据
cluster_means = feature.groupby('聚类名称')[['登录天数', '总付费金额_y', '总资源消耗']].mean()
# 归一化到0-1
from sklearn.preprocessing import MinMaxScaler
scaler_radar = MinMaxScaler()
cluster_means_norm = pd.DataFrame(scaler_radar.fit_transform(cluster_means), 
                                   index=cluster_means.index,
                                   columns=cluster_means.columns)

# 雷达图参数
categories = ['登录天数', '付费金额', '资源消耗']
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

for name in cluster_means_norm.index:
    values = cluster_means_norm.loc[name].tolist()
    values += values[:1]
    ax4.plot(angles, values, 'o-', linewidth=2, label=name, color=colors[name])
    ax4.fill(angles, values, alpha=0.1, color=colors[name])

ax4.set_xticks(angles[:-1])
ax4.set_xticklabels(categories, fontsize=11)
ax4.set_ylim(0, 1)
ax4.set_title('(d) 各聚类特征雷达图', fontsize=14)
ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

plt.tight_layout()
plt.savefig('图3-1_玩家聚类结果.png', dpi=300, bbox_inches='tight')
print("✅ 已保存: 图3-1_玩家聚类结果.png")

# ==================== 输出统计表格 ====================
print("\n" + "="*60)
print("表3-1 玩家聚类结果")
print("="*60)

result = feature.groupby('聚类名称').agg({
    '登录天数': ['min', 'max', 'mean'],
    '总付费金额_y': ['mean'],
    '玩家ID': 'count'
}).round(2)

result.columns = ['登录天数_最小', '登录天数_最大', '登录天数_平均', '平均付费(元)', '人数']
result['占比'] = (result['人数'] / len(feature) * 100).round(1)

# 按付费金额排序
result = result.sort_values('平均付费(元)', ascending=False)

print(result)

print("\n✅ 完成！")
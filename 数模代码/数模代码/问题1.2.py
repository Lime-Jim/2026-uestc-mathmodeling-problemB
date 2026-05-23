import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ✨ 核心修改 1：配置 matplotlib 支持中文和负号显示
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 指定默认字体为黑体
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号

# 读取基础表和每日日志
base_df = pd.read_csv("clean_output/01_玩家基础信息表.csv")
daily_df = pd.read_csv("clean_output/05_玩家每日完整日志表.csv")

# 转换日期格式
base_df["注册时间"] = pd.to_datetime(base_df["注册时间"])
daily_df["日期"] = pd.to_datetime(daily_df["日期"])

# 计算每一条记录属于玩家注册的第几天 (Age)
daily_merge = daily_df.merge(
    base_df[["玩家ID", "注册时间"]], on="玩家ID", how="left"
)
daily_merge["注册后第几天"] = (
    daily_merge["日期"] - daily_merge["注册时间"]
).dt.days

# 统计每个 Age 下，实际登录的用户数
retention_counts = (
    daily_merge[daily_merge["是否登录"] == 1]
    .groupby("注册后第几天")["玩家ID"]
    .nunique()
)
total_users = base_df["玩家ID"].nunique()

# 计算各天留存率并规范化为连续的 0-31 天
retention_rate = (retention_counts / total_users).reindex(
    range(0, 32), fill_value=0
)

# ========================================================
# 第二小题：流失关键节点（危险率分析与绘图）
# ========================================================
rates = retention_rate.values
hazard_rates = []
hazard_indexes = []

for i in range(1, 31):  # 计算第 1 天到第 30 天的每日流失风险
    p_previous = rates[i - 1]
    p_current = rates[i]

    if p_previous > 0:
        # 危险率公式：(上一天的留存率 - 今天的留存率) / 上一天的留存率
        hazard = (p_previous - p_current) / p_previous
    else:
        hazard = 0

    hazard_rates.append(hazard * 100)
    hazard_indexes.append(i)

# 转换为 Series
hazard_series = pd.Series(hazard_rates, index=hazard_indexes)

print("====== 玩家流失危险率前 5 高峰天数 ======")
print(hazard_series.sort_values(ascending=False).head(5))

# 绘制流失危险率图线（此处采用折线+阴影填充，比单纯柱状图更适合数学建模论文的“图线”风格）
plt.figure(figsize=(10, 5))
# ✨ 核心修改 2：把图例标签 label 改为中文
plt.plot(
    hazard_series.index,
    hazard_series.values,
    color="#d62728",
    marker="o",
    linewidth=2,
    label="每日流失危险率",
)
plt.fill_between(
    hazard_series.index, hazard_series.values, color="#d62728", alpha=0.15
)

# ✨ 核心修改 3：将标题、横纵坐标的标签全部改为中文
plt.title("玩家流失峰值风险分析 (注册后 1-30 天)", fontsize=14, fontweight="bold")
plt.xlabel("注册后的天数 (第 t 天)", fontsize=12)
plt.ylabel("流失危险率 / 条件流失概率 (%)", fontsize=12)

plt.grid(True, linestyle="--", alpha=0.5)
plt.xlim(1, 30)
plt.xticks(range(1, 31, 2))  # 每隔2天显示一个坐标刻度
plt.legend(loc="upper right", fontsize=11)

# 仅保存第二小题的流失高峰图线
plt.savefig(
    "clean_output/churn_hazard_peaks.png", dpi=300, bbox_inches="tight"
)
plt.show()
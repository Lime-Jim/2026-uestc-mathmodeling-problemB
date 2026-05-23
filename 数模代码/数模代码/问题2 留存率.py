import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体，按顺序尝试 Windows 常见中文字体
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "KaiTi",
    "Arial Unicode MS"
]
matplotlib.rcParams["axes.unicode_minus"] = False

# =========================
# 1. 路径设置
# =========================
input_dir = "clean_output"
output_dir = "retention_output"
os.makedirs(output_dir, exist_ok=True)

base_path = os.path.join(input_dir, "01_玩家基础信息表.csv")
daily_path = os.path.join(input_dir, "05_玩家每日完整日志表.csv")

# =========================
# 2. 读取数据
# =========================
print("正在读取数据...")

base = pd.read_csv(base_path, encoding="utf-8-sig")
daily = pd.read_csv(daily_path, encoding="utf-8-sig")

base["玩家ID"] = base["玩家ID"].astype(str)
daily["玩家ID"] = daily["玩家ID"].astype(str)

base["注册时间"] = pd.to_datetime(base["注册时间"], errors="coerce").dt.date
daily["日期"] = pd.to_datetime(daily["日期"], errors="coerce").dt.date

daily["是否登录"] = pd.to_numeric(daily["是否登录"], errors="coerce").fillna(0).astype(int)

# 去掉异常日期
base = base.dropna(subset=["注册时间"])
daily = daily.dropna(subset=["日期"])

# 数据最大日期，用于判断哪些玩家有资格计算 D7 / D14 / D30
data_end_date = max(daily["日期"])
print(f"数据最大日期：{data_end_date}")

# =========================
# 3. 整理每日登录表
# =========================
# 同一玩家同一天如果有多条记录，只要有一次登录，就认为当天登录
daily_login = daily.groupby(["玩家ID", "日期"], as_index=False)["是否登录"].max()

# =========================
# 4. 计算指定天数留存率
# =========================
def calc_retention(day_n):
    """
    day_n = 1 表示次日留存
    day_n = 7 表示 7 日留存
    """
    temp = base[["玩家ID", "注册时间"]].copy()
    temp["目标日期"] = pd.to_datetime(temp["注册时间"]) + pd.to_timedelta(day_n, unit="D")
    temp["目标日期"] = temp["目标日期"].dt.date

    # 只保留有资格观察到该天的玩家
    temp = temp[temp["目标日期"] <= data_end_date].copy()

    if len(temp) == 0:
        return {
            "留存天数": day_n,
            "可观察玩家数": 0,
            "留存玩家数": 0,
            "留存率": None
        }

    merged = temp.merge(
        daily_login,
        left_on=["玩家ID", "目标日期"],
        right_on=["玩家ID", "日期"],
        how="left"
    )

    merged["是否登录"] = merged["是否登录"].fillna(0).astype(int)

    total_users = len(merged)
    retained_users = merged["是否登录"].sum()
    retention_rate = retained_users / total_users

    return {
        "留存天数": day_n,
        "可观察玩家数": total_users,
        "留存玩家数": retained_users,
        "留存率": retention_rate
    }

# =========================
# 5. 计算 D1 到 D30 留存曲线
# =========================
print("正在计算 D1-D30 留存率...")

retention_results = []
for day in range(1, 31):
    retention_results.append(calc_retention(day))

retention_df = pd.DataFrame(retention_results)
retention_df["留存率_百分比"] = retention_df["留存率"] * 100

# 保存完整留存曲线
curve_path = os.path.join(output_dir, "retention_curve_D1_D30.csv")
retention_df.to_csv(curve_path, index=False, encoding="utf-8-sig")

print(f"留存曲线结果已保存：{curve_path}")

# =========================
# 6. 提取重点留存率：次日、7日、14日、30日
# =========================
key_days = [1, 7, 14, 30]
key_retention = retention_df[retention_df["留存天数"].isin(key_days)].copy()

key_path = os.path.join(output_dir, "key_retention_D1_D7_D14_D30.csv")
key_retention.to_csv(key_path, index=False, encoding="utf-8-sig")

print("\n关键留存率：")
for _, row in key_retention.iterrows():
    day = int(row["留存天数"])
    total_users = int(row["可观察玩家数"])
    retained_users = int(row["留存玩家数"])

    if pd.isna(row["留存率"]):
        print(f"D{day}: 无法计算，数据周期不足")
    else:
        print(f"D{day}: {row['留存率_百分比']:.2f}%  ({retained_users}/{total_users})")

print(f"\n关键留存结果已保存：{key_path}")

# =========================
# 7. 绘制 D1-D30 留存率曲线
# =========================
plot_df = retention_df.dropna(subset=["留存率_百分比"]).copy()

plt.figure(figsize=(10, 6))
plt.plot(plot_df["留存天数"], plot_df["留存率_百分比"], marker="o")

plt.title("整体玩家 D1-D30 留存率曲线")
plt.xlabel("注册后第 N 天")
plt.ylabel("留存率（%）")
plt.xticks(range(1, 31))
plt.grid(True, linestyle="--", alpha=0.5)

# 标注重点天数
for day in key_days:
    row = retention_df[retention_df["留存天数"] == day]
    if len(row) > 0 and not pd.isna(row.iloc[0]["留存率_百分比"]):
        x = day
        y = row.iloc[0]["留存率_百分比"]
        plt.scatter(x, y)
        plt.text(x, y, f"D{day}: {y:.2f}%", fontsize=9, ha="left", va="bottom")

plt.tight_layout()

fig_path = os.path.join(output_dir, "整体玩家留存率曲线_D1_D30.png")
plt.savefig(fig_path, dpi=300)
plt.show()

print(f"\n留存率曲线图已保存：{fig_path}")
print("\n完成！")
import os
import json
import gc
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# =========================
# 0. 中文字体设置
# =========================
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
clean_dir = "clean_output"
output_dir = "question2_2_output"
os.makedirs(output_dir, exist_ok=True)

base_path = os.path.join(clean_dir, "01_玩家基础信息表.csv")
behavior_path = "pickdata2.csv"

print("=" * 70)
print("问题2.2：首次付费时间、等级分布与后续留存分析")
print("=" * 70)

# =========================
# 2. 读取玩家基础信息表
# =========================
base = pd.read_csv(base_path, encoding="utf-8-sig")

base["玩家ID"] = base["玩家ID"].astype(str)
base["注册时间"] = pd.to_datetime(base["注册时间"], errors="coerce")
base["最后活跃时间"] = pd.to_datetime(base["最后活跃时间"], errors="coerce")

base = base.dropna(subset=["注册时间", "最后活跃时间"])

# =========================
# 3. 从 pickdata2.csv 提取 payment 事件
# =========================
print("正在提取付费事件...")

payment_records = []
chunksize = 100000

for chunk_idx, chunk in enumerate(pd.read_csv(
    behavior_path,
    chunksize=chunksize,
    encoding="utf-8-sig",
    low_memory=False
)):
    if chunk_idx % 10 == 0:
        print(f"   处理第 {chunk_idx} 块...")

    chunk.columns = [str(c).strip().replace("\ufeff", "") for c in chunk.columns]

    if "account_id" not in chunk.columns or "event" not in chunk.columns:
        continue

    pay_chunk = chunk[chunk["event"].astype(str).str.lower() == "payment"].copy()

    if len(pay_chunk) == 0:
        continue

    for _, row in pay_chunk.iterrows():
        uid = str(row.get("account_id", ""))
        pay_time = pd.to_datetime(row.get("dt", None), errors="coerce")

        if uid == "" or pd.isna(pay_time):
            continue

        event_data_raw = row.get("event_data", "{}")

        pay_amount = np.nan
        goods_name = "unknown"
        goods_id = "unknown"
        pay_method = "unknown"
        pay_type = "unknown"
        is_first_pay_event = np.nan

        try:
            event_data = json.loads(event_data_raw) if isinstance(event_data_raw, str) else {}
            pay_amount = event_data.get("pay_amount", np.nan)
            goods_name = event_data.get("goods_name", "unknown")
            goods_id = event_data.get("goods_id", "unknown")
            pay_method = event_data.get("pay_method", "unknown")
            pay_type = event_data.get("pay_type", "unknown")
            is_first_pay_event = event_data.get("is_first_pay", np.nan)
        except Exception:
            pass

        current_level = row.get("current_level", np.nan)
        first_pay_level = row.get("first_pay_level", np.nan)
        first_pay_time = row.get("first_pay_time", np.nan)
        total_pay = row.get("total_pay", np.nan)

        payment_records.append({
            "玩家ID": uid,
            "付费时间": pay_time,
            "本次付费金额": pd.to_numeric(pay_amount, errors="coerce"),
            "商品ID": goods_id,
            "商品名称": goods_name,
            "支付方式": pay_method,
            "本地价格": pay_type,
            "是否首付事件标记": is_first_pay_event,
            "付费时等级": pd.to_numeric(current_level, errors="coerce"),
            "系统记录首次付费等级": pd.to_numeric(first_pay_level, errors="coerce"),
            "系统记录首次付费时间": pd.to_datetime(first_pay_time, errors="coerce"),
            "累计付费金额": pd.to_numeric(total_pay, errors="coerce")
        })

    del chunk, pay_chunk
    gc.collect()

payment_df = pd.DataFrame(payment_records)

payment_path = os.path.join(output_dir, "问题2_2_全部付费事件表.csv")
payment_df.to_csv(payment_path, index=False, encoding="utf-8-sig")

print(f"全部付费事件表已保存：{payment_path}")
print(f"付费事件数：{len(payment_df)}")

if len(payment_df) == 0:
    raise ValueError("没有提取到 payment 事件，请检查 pickdata2.csv 中 event 字段是否存在 payment。")

# =========================
# 4. 提取每个玩家首次付费记录
# =========================
payment_df = payment_df.sort_values(["玩家ID", "付费时间"])

first_pay = payment_df.groupby("玩家ID", as_index=False).first()

first_pay = first_pay.rename(columns={
    "付费时间": "首次付费时间",
    "本次付费金额": "首次付费金额",
    "商品名称": "首次付费商品",
    "商品ID": "首次付费商品ID",
    "支付方式": "首次支付方式",
    "本地价格": "首次付费本地价格",
    "付费时等级": "首次付费时等级",
    "累计付费金额": "首次付费时累计付费金额"
})

# 计算玩家总付费金额：取最大累计付费金额，不累加 total_pay
total_pay = payment_df.groupby("玩家ID")["累计付费金额"].max().reset_index()
total_pay = total_pay.rename(columns={"累计付费金额": "总付费金额"})

pay_count = payment_df.groupby("玩家ID")["付费时间"].count().reset_index()
pay_count = pay_count.rename(columns={"付费时间": "付费次数"})

first_pay = first_pay.merge(total_pay, on="玩家ID", how="left")
first_pay = first_pay.merge(pay_count, on="玩家ID", how="left")

# 合并基础信息
first_pay = first_pay.merge(
    base[["玩家ID", "注册时间", "最后活跃时间"]],
    on="玩家ID",
    how="left"
)

# =========================
# 5. 构造首次付费时间与后续留存指标
# =========================
first_pay["首次付费间隔_小时"] = (
    first_pay["首次付费时间"] - first_pay["注册时间"]
).dt.total_seconds() / 3600

first_pay["首次付费生命周期天数"] = (
    first_pay["首次付费时间"].dt.floor("D") - first_pay["注册时间"].dt.floor("D")
).dt.days + 1

first_pay["首付后留存天数"] = (
    first_pay["最后活跃时间"].dt.floor("D") - first_pay["首次付费时间"].dt.floor("D")
).dt.days + 1

first_pay["首付后留存天数"] = first_pay["首付后留存天数"].clip(lower=1)

first_pay["30天内首付后留存天数"] = first_pay["首付后留存天数"].clip(upper=30)

# =========================
# 6. 首付金额分组
# =========================
def amount_group(x):
    if pd.isna(x):
        return "未知"
    elif x <= 0.99:
        return "低首付(≤0.99)"
    elif x < 9.99:
        return "中首付(1.00-9.98)"
    else:
        return "高首付(≥9.99)"

first_pay["首付金额分组"] = first_pay["首次付费金额"].apply(amount_group)

# 首付等级分组
def level_group(x):
    if pd.isna(x):
        return "未知"
    elif x <= 5:
        return "1-5级"
    elif x <= 10:
        return "6-10级"
    elif x <= 15:
        return "11-15级"
    elif x <= 20:
        return "16-20级"
    else:
        return "20级以上"

first_pay["首次付费等级分组"] = first_pay["首次付费时等级"].apply(level_group)

# 首付时间分组
def time_group(hours):
    if pd.isna(hours):
        return "未知"
    elif hours <= 1:
        return "1小时内"
    elif hours <= 6:
        return "1-6小时"
    elif hours <= 24:
        return "6-24小时"
    elif hours <= 72:
        return "1-3天"
    elif hours <= 168:
        return "3-7天"
    else:
        return "7天后"

first_pay["首次付费时间分组"] = first_pay["首次付费间隔_小时"].apply(time_group)

first_pay_path = os.path.join(output_dir, "问题2_2_玩家首次付费表.csv")
first_pay.to_csv(first_pay_path, index=False, encoding="utf-8-sig")

print(f"玩家首次付费表已保存：{first_pay_path}")
print(f"首次付费玩家数：{len(first_pay)}")

# =========================
# 7. 首次付费时间分布
# =========================
time_dist = first_pay.groupby("首次付费时间分组").agg(
    玩家数=("玩家ID", "count"),
    平均首付金额=("首次付费金额", "mean"),
    平均首付后留存天数=("30天内首付后留存天数", "mean")
).reset_index()

time_order = ["1小时内", "1-6小时", "6-24小时", "1-3天", "3-7天", "7天后", "未知"]
time_dist["排序"] = time_dist["首次付费时间分组"].apply(lambda x: time_order.index(x) if x in time_order else 99)
time_dist = time_dist.sort_values("排序").drop(columns=["排序"])

time_dist_path = os.path.join(output_dir, "问题2_2_首次付费时间分布.csv")
time_dist.to_csv(time_dist_path, index=False, encoding="utf-8-sig")

# =========================
# 8. 首次付费等级分布
# =========================
level_dist = first_pay.groupby("首次付费等级分组").agg(
    玩家数=("玩家ID", "count"),
    平均首付金额=("首次付费金额", "mean"),
    平均首付后留存天数=("30天内首付后留存天数", "mean")
).reset_index()

level_order = ["1-5级", "6-10级", "11-15级", "16-20级", "20级以上", "未知"]
level_dist["排序"] = level_dist["首次付费等级分组"].apply(lambda x: level_order.index(x) if x in level_order else 99)
level_dist = level_dist.sort_values("排序").drop(columns=["排序"])

level_dist_path = os.path.join(output_dir, "问题2_2_首次付费等级分布.csv")
level_dist.to_csv(level_dist_path, index=False, encoding="utf-8-sig")

# =========================
# 9. 首付金额与后续留存关系
# =========================
amount_retention = first_pay.groupby("首付金额分组").agg(
    玩家数=("玩家ID", "count"),
    平均首付金额=("首次付费金额", "mean"),
    平均首付后留存天数=("30天内首付后留存天数", "mean"),
    中位数首付后留存天数=("30天内首付后留存天数", "median"),
    平均总付费金额=("总付费金额", "mean"),
    中位数总付费金额=("总付费金额", "median")
).reset_index()

amount_order = ["低首付(≤0.99)", "中首付(1.00-9.98)", "高首付(≥9.99)", "未知"]
amount_retention["排序"] = amount_retention["首付金额分组"].apply(lambda x: amount_order.index(x) if x in amount_order else 99)
amount_retention = amount_retention.sort_values("排序").drop(columns=["排序"])

amount_retention_path = os.path.join(output_dir, "问题2_2_首付金额与后续留存关系.csv")
amount_retention.to_csv(amount_retention_path, index=False, encoding="utf-8-sig")

# =========================
# 10. 输出核心结果
# =========================
print("\n首次付费时间分布：")
print(time_dist)

print("\n首次付费等级分布：")
print(level_dist)

print("\n首付金额与后续留存关系：")
print(amount_retention)

# =========================
# 11. 绘图
# =========================

# 图1：首次付费时间分布
plt.figure(figsize=(9, 6))
plt.bar(time_dist["首次付费时间分组"], time_dist["玩家数"])
plt.title("首次付费时间分布", fontsize=15)
plt.xlabel("首次付费发生时间")
plt.ylabel("玩家数")
plt.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()

fig1_path = os.path.join(output_dir, "图1_首次付费时间分布.png")
plt.savefig(fig1_path, dpi=300)
plt.show()

# 图2：首次付费等级分布
plt.figure(figsize=(9, 6))
plt.bar(level_dist["首次付费等级分组"], level_dist["玩家数"])
plt.title("首次付费等级分布", fontsize=15)
plt.xlabel("首次付费等级阶段")
plt.ylabel("玩家数")
plt.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()

fig2_path = os.path.join(output_dir, "图2_首次付费等级分布.png")
plt.savefig(fig2_path, dpi=300)
plt.show()

# 图3：不同首付金额组的后续留存天数
plt.figure(figsize=(9, 6))
plt.bar(amount_retention["首付金额分组"], amount_retention["平均首付后留存天数"])
plt.title("不同首付金额组的后续留存天数", fontsize=15)
plt.xlabel("首付金额分组")
plt.ylabel("平均30天内首付后留存天数")
plt.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()

fig3_path = os.path.join(output_dir, "图3_首付金额与后续留存天数.png")
plt.savefig(fig3_path, dpi=300)
plt.show()

# 图4：首付金额与总付费金额关系
plt.figure(figsize=(9, 6))
plt.scatter(first_pay["首次付费金额"], first_pay["总付费金额"], alpha=0.65)
plt.title("首付金额与总付费金额关系", fontsize=15)
plt.xlabel("首次付费金额")
plt.ylabel("总付费金额")
plt.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()

fig4_path = os.path.join(output_dir, "图4_首付金额与总付费金额散点图.png")
plt.savefig(fig4_path, dpi=300)
plt.show()

print("\n生成文件：")
print(payment_path)
print(first_pay_path)
print(time_dist_path)
print(level_dist_path)
print(amount_retention_path)
print(fig1_path)
print(fig2_path)
print(fig3_path)
print(fig4_path)

print("\n问题2.2 完成！")
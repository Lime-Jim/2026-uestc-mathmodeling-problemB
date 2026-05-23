import os
import pandas as pd
import numpy as np

# =========================
# 1. 路径设置
# =========================
clean_dir = "clean_output"
q21_dir = "question2_1_output"
q22_dir = "question2_2_output"
output_dir = "question2_feature_output"

os.makedirs(output_dir, exist_ok=True)

feature_path = os.path.join(clean_dir, "05_玩家特征宽表.csv")
daily_q21_path = os.path.join(q21_dir, "问题2_1_玩家每日资源等级分析表.csv")
first_pay_path = os.path.join(q22_dir, "问题2_2_玩家首次付费表.csv")

print("=" * 70)
print("第三步：合并 2.1 与 2.2 结果到玩家级宽表")
print("=" * 70)

# =========================
# 2. 读取基础玩家宽表
# =========================
feature = pd.read_csv(feature_path, encoding="utf-8-sig")
feature["玩家ID"] = feature["玩家ID"].astype(str)

print(f"基础玩家宽表：{len(feature)} 行，{len(feature.columns)} 列")

# =========================
# 3. 读取 2.1 玩家每日资源等级分析表
# =========================
daily = pd.read_csv(daily_q21_path, encoding="utf-8-sig")
daily["玩家ID"] = daily["玩家ID"].astype(str)

# 数值列处理
num_cols = [
    "当前等级",
    "等级提升量",
    "是否等级停滞",
    "当日资源消耗总量",
    "当天在线时长_分钟",
    "金币存量",
    "钻石存量",
    "生命周期第几天",
    "未来7日流失"
]

for col in num_cols:
    if col in daily.columns:
        daily[col] = pd.to_numeric(daily[col], errors="coerce").fillna(0)

# =========================
# 4. 从 2.1 构造玩家级成长/资源特征
# =========================
agg_dict = {}

if "等级提升量" in daily.columns:
    agg_dict["总等级提升量"] = ("等级提升量", "sum")
    agg_dict["日均等级提升量"] = ("等级提升量", "mean")
    agg_dict["最大单日等级提升量"] = ("等级提升量", "max")

if "是否等级停滞" in daily.columns:
    agg_dict["等级停滞天数"] = ("是否等级停滞", "sum")
    agg_dict["等级停滞率"] = ("是否等级停滞", "mean")

if "当日资源消耗总量" in daily.columns:
    agg_dict["Q2总资源消耗"] = ("当日资源消耗总量", "sum")
    agg_dict["Q2日均资源消耗"] = ("当日资源消耗总量", "mean")
    agg_dict["最大单日资源消耗"] = ("当日资源消耗总量", "max")

if "金币存量" in daily.columns:
    agg_dict["金币存量均值"] = ("金币存量", "mean")
    agg_dict["金币存量最小值"] = ("金币存量", "min")
    agg_dict["金币存量中位数"] = ("金币存量", "median")

if "钻石存量" in daily.columns:
    agg_dict["钻石存量均值"] = ("钻石存量", "mean")
    agg_dict["钻石存量最小值"] = ("钻石存量", "min")
    agg_dict["钻石存量中位数"] = ("钻石存量", "median")

if "未来7日流失" in daily.columns:
    agg_dict["未来7日流失风险均值"] = ("未来7日流失", "mean")

q21_player = daily.groupby("玩家ID").agg(**agg_dict).reset_index()

# =========================
# 5. 卡点阶段停留天数
# =========================
# 重点卡点：11-15级、16-20级
if "等级阶段" in daily.columns:
    stage_pivot = daily.pivot_table(
        index="玩家ID",
        columns="等级阶段",
        values="生命周期第几天",
        aggfunc="count",
        fill_value=0
    ).reset_index()

    rename_stage = {}
    for col in stage_pivot.columns:
        if col != "玩家ID":
            rename_stage[col] = f"{col}_停留天数"

    stage_pivot = stage_pivot.rename(columns=rename_stage)

    q21_player = q21_player.merge(stage_pivot, on="玩家ID", how="left")

    # 单独构造核心卡点天数
    for col in ["11-15级_停留天数", "16-20级_停留天数"]:
        if col not in q21_player.columns:
            q21_player[col] = 0

    q21_player["核心卡点停留天数"] = (
        q21_player["11-15级_停留天数"] +
        q21_player["16-20级_停留天数"]
    )
else:
    q21_player["11-15级_停留天数"] = 0
    q21_player["16-20级_停留天数"] = 0
    q21_player["核心卡点停留天数"] = 0

# =========================
# 6. 构造资源缺口指数
# =========================
# 资源缺口程度 = 等级停滞率 × 日均资源消耗
# 含义：资源消耗越高、停滞越严重，资源缺口越大
if "等级停滞率" in q21_player.columns and "Q2日均资源消耗" in q21_player.columns:
    q21_player["资源缺口指数"] = q21_player["等级停滞率"] * q21_player["Q2日均资源消耗"]
else:
    q21_player["资源缺口指数"] = 0

# 钻石风险标记：当前数据中阈值为 0
if "钻石存量最小值" in q21_player.columns:
    q21_player["是否低钻石风险"] = (q21_player["钻石存量最小值"] <= 0).astype(int)
else:
    q21_player["是否低钻石风险"] = 0

print(f"2.1 玩家级特征：{len(q21_player)} 行，{len(q21_player.columns)} 列")

q21_out = os.path.join(output_dir, "问题2_1_玩家级资源成长特征.csv")
q21_player.to_csv(q21_out, index=False, encoding="utf-8-sig")

# =========================
# 7. 读取 2.2 首次付费表
# =========================
first_pay = pd.read_csv(first_pay_path, encoding="utf-8-sig")
first_pay["玩家ID"] = first_pay["玩家ID"].astype(str)

# 需要保留的首次付费特征
pay_keep_cols = [
    "玩家ID",
    "首次付费时间",
    "首次付费金额",
    "首次付费商品",
    "首次支付方式",
    "首次付费本地价格",
    "首次付费时等级",
    "首次付费间隔_小时",
    "首次付费生命周期天数",
    "首付后留存天数",
    "30天内首付后留存天数",
    "首付金额分组",
    "首次付费等级分组",
    "首次付费时间分组",
    "总付费金额",
    "付费次数"
]

pay_keep_cols = [col for col in pay_keep_cols if col in first_pay.columns]
q22_player = first_pay[pay_keep_cols].copy()

# 付费玩家标记
q22_player["是否付费玩家"] = 1

# 首日付费、前三日付费、七日内付费
if "首次付费生命周期天数" in q22_player.columns:
    q22_player["是否首日付费"] = (q22_player["首次付费生命周期天数"] <= 1).astype(int)
    q22_player["是否前三日付费"] = (q22_player["首次付费生命周期天数"] <= 3).astype(int)
    q22_player["是否七日内付费"] = (q22_player["首次付费生命周期天数"] <= 7).astype(int)
else:
    q22_player["是否首日付费"] = 0
    q22_player["是否前三日付费"] = 0
    q22_player["是否七日内付费"] = 0

print(f"2.2 首付玩家特征：{len(q22_player)} 行，{len(q22_player.columns)} 列")

q22_out = os.path.join(output_dir, "问题2_2_玩家级首次付费特征.csv")
q22_player.to_csv(q22_out, index=False, encoding="utf-8-sig")

# =========================
# 8. 合并到最终玩家宽表
# =========================
merged = feature.merge(q21_player, on="玩家ID", how="left")
merged = merged.merge(q22_player, on="玩家ID", how="left", suffixes=("", "_首付表"))

# =========================
# 9. 处理总付费金额列
# =========================
# 如果基础宽表和首付表都有总付费金额，优先使用首付表中 max(total_pay) 的结果
if "总付费金额_首付表" in merged.columns:
    if "总付费金额" in merged.columns:
        merged["总付费金额"] = merged["总付费金额_首付表"].fillna(merged["总付费金额"])
        merged = merged.drop(columns=["总付费金额_首付表"])
    else:
        merged = merged.rename(columns={"总付费金额_首付表": "总付费金额"})

# =========================
# 10. 缺失值处理
# =========================
# 未出现在首次付费表的玩家就是未付费玩家
for col in ["是否付费玩家", "是否首日付费", "是否前三日付费", "是否七日内付费"]:
    if col in merged.columns:
        merged[col] = merged[col].fillna(0).astype(int)

# 数值列填 0
numeric_cols = merged.select_dtypes(include=[np.number]).columns
merged[numeric_cols] = merged[numeric_cols].fillna(0)

# 文本列填“未付费”或“未知”
text_fill_cols = [
    "首次付费商品",
    "首次支付方式",
    "首次付费本地价格",
    "首付金额分组",
    "首次付费等级分组",
    "首次付费时间分组"
]

for col in text_fill_cols:
    if col in merged.columns:
        merged[col] = merged[col].fillna("未付费")

# =========================
# 11. 给 2.3 回归模型准备目标变量
# =========================
if "总付费金额" in merged.columns:
    merged["总付费金额"] = pd.to_numeric(merged["总付费金额"], errors="coerce").fillna(0)
    merged["log总付费金额"] = np.log1p(merged["总付费金额"])
else:
    merged["总付费金额"] = 0
    merged["log总付费金额"] = 0

# 付费二分类目标，也可以给后续分类模型用
merged["是否付费"] = (merged["总付费金额"] > 0).astype(int)

# =========================
# 12. 保存最终宽表
# =========================
final_path = os.path.join(output_dir, "问题2_玩家级建模宽表.csv")
merged.to_csv(final_path, index=False, encoding="utf-8-sig")

print("\n合并完成！")
print(f"最终玩家级宽表：{len(merged)} 行，{len(merged.columns)} 列")
print(f"已保存：{final_path}")

print("\n同时生成：")
print(q21_out)
print(q22_out)

# =========================
# 13. 简单检查
# =========================
print("\n宽表核心字段检查：")
check_cols = [
    "玩家ID",
    "总付费金额",
    "log总付费金额",
    "是否付费",
    "日均在线_分钟",
    "总资源消耗",
    "等级停滞天数",
    "等级停滞率",
    "资源缺口指数",
    "核心卡点停留天数",
    "首次付费金额",
    "首次付费时等级",
    "首次付费生命周期天数",
    "30天内首付后留存天数",
    "是否加入联盟",
    "是否付费玩家"
]

exist_cols = [col for col in check_cols if col in merged.columns]
print(merged[exist_cols].head())

print("\n第三步完成，可以继续做 2.3 总付费金额回归模型。")
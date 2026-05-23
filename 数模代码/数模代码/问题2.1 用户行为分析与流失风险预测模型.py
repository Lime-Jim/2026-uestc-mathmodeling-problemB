import os
import gc
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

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
output_dir = "question2_1_output"
os.makedirs(output_dir, exist_ok=True)

base_path = os.path.join(clean_dir, "01_玩家基础信息表.csv")
daily_path = os.path.join(clean_dir, "05_玩家每日完整日志表.csv")
state_raw_path = "pickdata1.csv"

print("=" * 70)
print("问题2.1：资源消耗、等级提升速度与流失风险分析")
print("=" * 70)

# =========================
# 2. 读取基础表与每日完整日志表
# =========================
base = pd.read_csv(base_path, encoding="utf-8-sig")
daily = pd.read_csv(daily_path, encoding="utf-8-sig")

base["玩家ID"] = base["玩家ID"].astype(str)
daily["玩家ID"] = daily["玩家ID"].astype(str)

base["注册时间"] = pd.to_datetime(base["注册时间"], errors="coerce")
base["最后活跃时间"] = pd.to_datetime(base["最后活跃时间"], errors="coerce")
daily["日期"] = pd.to_datetime(daily["日期"], errors="coerce")

daily["是否登录"] = pd.to_numeric(daily["是否登录"], errors="coerce").fillna(0).astype(int)
daily["当天在线时长_分钟"] = pd.to_numeric(
    daily["当天在线时长_分钟"], errors="coerce"
).fillna(0)

# 识别资源消耗列
possible_resource_cols = ["粮食", "木材", "矿石", "金币", "钻石", "道具/宝箱"]
resource_cols = [c for c in possible_resource_cols if c in daily.columns]

for col in resource_cols:
    daily[col] = pd.to_numeric(daily[col], errors="coerce").fillna(0)

if len(resource_cols) > 0:
    daily["当日资源消耗总量"] = daily[resource_cols].sum(axis=1)
else:
    daily["当日资源消耗总量"] = 0

# =========================
# 3. 从 pickdata1 中提取每日等级、金币、钻石存量
# =========================
print("正在从 pickdata1.csv 提取每日等级、金币、钻石存量...")

need_cols = [
    "account_id", "dt", "current_level",
    "current_gold", "current_diamond"
]

temp_state_path = os.path.join(output_dir, "_temp_daily_state.csv")
first_write = True

chunksize = 100000

for chunk_idx, chunk in enumerate(pd.read_csv(state_raw_path, chunksize=chunksize, encoding="utf-8-sig", low_memory=False)):
    if chunk_idx % 10 == 0:
        print(f"   处理第 {chunk_idx} 块...")

    chunk.columns = [str(c).strip().replace("\ufeff", "") for c in chunk.columns]

    if "account_id" not in chunk.columns or "dt" not in chunk.columns:
        continue

    use_cols = [c for c in need_cols if c in chunk.columns]
    tmp = chunk[use_cols].copy()

    tmp["玩家ID"] = tmp["account_id"].astype(str)
    tmp["时间"] = pd.to_datetime(tmp["dt"], errors="coerce")
    tmp["日期"] = tmp["时间"].dt.floor("D")

    tmp = tmp.dropna(subset=["玩家ID", "日期"])

    for col in ["current_level", "current_gold", "current_diamond"]:
        if col not in tmp.columns:
            tmp[col] = np.nan
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")

    # 同一玩家同一天取最后一条状态
    tmp = tmp.sort_values(["玩家ID", "日期", "时间"])
    tmp = tmp.groupby(["玩家ID", "日期"], as_index=False).tail(1)

    out = tmp[["玩家ID", "日期", "current_level", "current_gold", "current_diamond"]].copy()

    out.to_csv(
        temp_state_path,
        mode="w" if first_write else "a",
        header=first_write,
        index=False,
        encoding="utf-8-sig"
    )
    first_write = False

    del chunk, tmp, out
    gc.collect()

if os.path.exists(temp_state_path):
    state_daily = pd.read_csv(temp_state_path, encoding="utf-8-sig")
    state_daily["玩家ID"] = state_daily["玩家ID"].astype(str)
    state_daily["日期"] = pd.to_datetime(state_daily["日期"], errors="coerce")
    state_daily = state_daily.sort_values(["玩家ID", "日期"])
    state_daily = state_daily.groupby(["玩家ID", "日期"], as_index=False).tail(1)
    os.remove(temp_state_path)
else:
    raise FileNotFoundError("没有成功生成每日状态数据，请检查 pickdata1.csv 是否存在。")

state_daily = state_daily.rename(columns={
    "current_level": "当前等级",
    "current_gold": "金币存量",
    "current_diamond": "钻石存量"
})

for col in ["当前等级", "金币存量", "钻石存量"]:
    state_daily[col] = pd.to_numeric(state_daily[col], errors="coerce")

# =========================
# 4. 合并每日行为、资源、状态
# =========================
df = daily.merge(
    base[["玩家ID", "注册时间", "最后活跃时间"]],
    on="玩家ID",
    how="left"
)

df = df.merge(
    state_daily,
    on=["玩家ID", "日期"],
    how="left"
)

df = df.sort_values(["玩家ID", "日期"])

# 状态字段向前填充：没有状态记录的日期沿用前一天状态
for col in ["当前等级", "金币存量", "钻石存量"]:
    df[col] = df.groupby("玩家ID")[col].ffill()
    df[col] = df[col].fillna(0)

df["生命周期第几天"] = (df["日期"] - df["注册时间"]).dt.days + 1
df = df[(df["生命周期第几天"] >= 1) & (df["生命周期第几天"] <= 30)].copy()

# 等级提升速度：当天等级 - 前一天等级
df["前一日等级"] = df.groupby("玩家ID")["当前等级"].shift(1)
df["等级提升量"] = df["当前等级"] - df["前一日等级"]
df["等级提升量"] = df["等级提升量"].fillna(0)
df.loc[df["等级提升量"] < 0, "等级提升量"] = 0

# 等级停滞：当天登录但等级没有提升
df["是否等级停滞"] = ((df["是否登录"] > 0) & (df["等级提升量"] <= 0)).astype(int)

# 等级阶段划分
bins = [0, 5, 10, 15, 20, 999]
labels = ["1-5级", "6-10级", "11-15级", "16-20级", "20级以上"]
df["等级阶段"] = pd.cut(df["当前等级"], bins=bins, labels=labels, right=True)

daily_model_path = os.path.join(output_dir, "问题2_1_玩家每日资源等级分析表.csv")
df.to_csv(daily_model_path, index=False, encoding="utf-8-sig")
print(f"每日分析表已保存：{daily_model_path}")

# =========================
# 5. 分析一：资源消耗与等级提升速度的量化关系
# =========================
stage_summary = df.groupby("等级阶段", observed=True).agg(
    样本天数=("玩家ID", "count"),
    平均等级提升量=("等级提升量", "mean"),
    等级停滞率=("是否等级停滞", "mean"),
    平均在线时长=("当天在线时长_分钟", "mean"),
    平均资源消耗总量=("当日资源消耗总量", "mean"),
    金币存量中位数=("金币存量", "median"),
    钻石存量中位数=("钻石存量", "median")
).reset_index()

stage_summary["等级停滞率"] = stage_summary["等级停滞率"] * 100

stage_path = os.path.join(output_dir, "问题2_1_等级阶段资源消耗与升级速度.csv")
stage_summary.to_csv(stage_path, index=False, encoding="utf-8-sig")

print("\n等级阶段资源消耗与升级速度：")
print(stage_summary)

# 相关性分析
corr_cols = ["当日资源消耗总量", "金币存量", "钻石存量", "当天在线时长_分钟", "等级提升量"]
corr_df = df[corr_cols].corr(method="spearman")

corr_path = os.path.join(output_dir, "问题2_1_资源存量消耗与等级提升_Spearman相关系数.csv")
corr_df.to_csv(corr_path, encoding="utf-8-sig")

print("\nSpearman 相关系数：")
print(corr_df)

# =========================
# 6. 识别“卡点”等级阶段
# 判定逻辑：
# 1）平均等级提升量低
# 2）等级停滞率高
# 3）资源消耗不低
# =========================
valid_stage = stage_summary[stage_summary["样本天数"] >= 20].copy()

if len(valid_stage) > 0:
    valid_stage["升级速度排名"] = valid_stage["平均等级提升量"].rank(ascending=True)
    valid_stage["停滞率排名"] = valid_stage["等级停滞率"].rank(ascending=False)
    valid_stage["资源消耗排名"] = valid_stage["平均资源消耗总量"].rank(ascending=False)

    valid_stage["卡点得分"] = (
        valid_stage["升级速度排名"] * 0.4 +
        valid_stage["停滞率排名"] * 0.4 +
        valid_stage["资源消耗排名"] * 0.2
    )

    stuck_stage = valid_stage.sort_values("卡点得分", ascending=True).head(3)
else:
    stuck_stage = pd.DataFrame()

stuck_path = os.path.join(output_dir, "问题2_1_疑似升级卡点等级阶段.csv")
stuck_stage.to_csv(stuck_path, index=False, encoding="utf-8-sig")

print("\n疑似升级卡点等级阶段：")
print(stuck_stage)

# =========================
# 7. 构造未来7日流失标签
# 定义：某个活跃日之后7天内没有再次登录，则认为进入流失风险
# =========================
print("\n正在构造未来7日流失标签...")

data_end_date = df["日期"].max()
login_df = df[df["是否登录"] > 0][["玩家ID", "日期"]].copy()

login_dict = login_df.groupby("玩家ID")["日期"].apply(list).to_dict()

def has_next_login(uid, cur_date, window=7):
    dates = login_dict.get(uid, [])
    start = cur_date + pd.Timedelta(days=1)
    end = cur_date + pd.Timedelta(days=window)
    for d in dates:
        if start <= d <= end:
            return 1
    return 0

active_df = df[df["是否登录"] > 0].copy()
active_df = active_df[active_df["日期"] + pd.Timedelta(days=7) <= data_end_date].copy()

active_df["未来7日是否有登录"] = active_df.apply(
    lambda r: has_next_login(r["玩家ID"], r["日期"], window=7),
    axis=1
)

active_df["未来7日流失"] = (active_df["未来7日是否有登录"] == 0).astype(int)

risk_data_path = os.path.join(output_dir, "问题2_1_未来7日流失风险建模数据.csv")
active_df.to_csv(risk_data_path, index=False, encoding="utf-8-sig")

# =========================
# 8. 钻石阈值：低于多少时流失风险陡增
# 使用一层决策树自动寻找最优分裂阈值
# =========================
risk_df = active_df.dropna(subset=["钻石存量", "金币存量", "未来7日流失"]).copy()
risk_df = risk_df[risk_df["钻石存量"] >= 0].copy()

if len(risk_df) >= 50 and risk_df["未来7日流失"].nunique() == 2:
    X_threshold = risk_df[["钻石存量"]]
    y_threshold = risk_df["未来7日流失"]

    min_leaf = max(10, int(len(risk_df) * 0.05))

    tree = DecisionTreeClassifier(
        max_depth=1,
        min_samples_leaf=min_leaf,
        random_state=42
    )

    tree.fit(X_threshold, y_threshold)

    threshold = tree.tree_.threshold[0]

    if threshold > -2:
        diamond_threshold = threshold
    else:
        diamond_threshold = risk_df["钻石存量"].quantile(0.25)

    low_risk = risk_df[risk_df["钻石存量"] <= diamond_threshold]["未来7日流失"].mean()
    high_risk = risk_df[risk_df["钻石存量"] > diamond_threshold]["未来7日流失"].mean()

else:
    diamond_threshold = risk_df["钻石存量"].quantile(0.25)
    low_risk = risk_df[risk_df["钻石存量"] <= diamond_threshold]["未来7日流失"].mean()
    high_risk = risk_df[risk_df["钻石存量"] > diamond_threshold]["未来7日流失"].mean()

threshold_df = pd.DataFrame([{
    "钻石风险阈值": diamond_threshold,
    "低于阈值样本流失率": low_risk,
    "高于阈值样本流失率": high_risk,
    "风险增幅": low_risk - high_risk
}])

threshold_path = os.path.join(output_dir, "问题2_1_钻石存量流失风险阈值.csv")
threshold_df.to_csv(threshold_path, index=False, encoding="utf-8-sig")

print("\n钻石存量流失风险阈值：")
print(threshold_df)

# 钻石分箱风险表
risk_df["钻石分箱"] = pd.qcut(
    risk_df["钻石存量"].rank(method="first"),
    q=5,
    labels=["最低20%", "较低20%", "中等20%", "较高20%", "最高20%"]
)

diamond_bin = risk_df.groupby("钻石分箱", observed=True).agg(
    样本数=("玩家ID", "count"),
    钻石均值=("钻石存量", "mean"),
    未来7日流失率=("未来7日流失", "mean"),
    平均等级=("当前等级", "mean"),
    平均在线时长=("当天在线时长_分钟", "mean")
).reset_index()

diamond_bin["未来7日流失率"] = diamond_bin["未来7日流失率"] * 100

diamond_bin_path = os.path.join(output_dir, "问题2_1_钻石分箱与流失率.csv")
diamond_bin.to_csv(diamond_bin_path, index=False, encoding="utf-8-sig")

# =========================
# 9. 金币、钻石与等级停滞、流失风险的关系
# 用逻辑回归做量化解释，不直接声称严格因果
# =========================
feature_cols = [
    "钻石存量",
    "金币存量",
    "当前等级",
    "当天在线时长_分钟",
    "当日资源消耗总量",
    "等级提升量"
]

logit_df = risk_df[feature_cols + ["未来7日流失"]].replace([np.inf, -np.inf], np.nan).dropna()

coef_result = []

if len(logit_df) >= 50 and logit_df["未来7日流失"].nunique() == 2:
    X = logit_df[feature_cols]
    y = logit_df["未来7日流失"]

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    clf.fit(X, y)
    pred_prob = clf.predict_proba(X)[:, 1]

    auc = roc_auc_score(y, pred_prob)

    coefs = clf.named_steps["model"].coef_[0]

    for col, coef in zip(feature_cols, coefs):
        coef_result.append({
            "变量": col,
            "标准化系数": coef,
            "影响方向": "增加流失风险" if coef > 0 else "降低流失风险"
        })

    coef_df = pd.DataFrame(coef_result)
    coef_df["AUC"] = auc

else:
    coef_df = pd.DataFrame(columns=["变量", "标准化系数", "影响方向", "AUC"])

coef_path = os.path.join(output_dir, "问题2_1_金币钻石与流失风险逻辑回归结果.csv")
coef_df.to_csv(coef_path, index=False, encoding="utf-8-sig")

print("\n金币、钻石与流失风险逻辑回归结果：")
print(coef_df)

# =========================
# 10. 礼包补给建议
# 根据低钻石、高流失风险、等级停滞样本的资源缺口判断
# =========================
high_risk_players = risk_df[
    (risk_df["钻石存量"] <= diamond_threshold) &
    (risk_df["是否等级停滞"] == 1)
].copy()

gift_suggestions = []

if len(high_risk_players) > 0:
    avg_gold = high_risk_players["金币存量"].median()
    avg_diamond = high_risk_players["钻石存量"].median()

    resource_need = {}
    for col in resource_cols:
        resource_need[col] = high_risk_players[col].mean() if col in high_risk_players.columns else 0

    top_resource = max(resource_need, key=resource_need.get) if resource_need else "通用资源"

    gift_suggestions.append({
        "触发条件": f"钻石存量 <= {diamond_threshold:.2f} 且出现等级停滞",
        "风险表现": f"低钻石组未来7日流失率为 {low_risk * 100:.2f}%，高钻石组为 {high_risk * 100:.2f}%",
        "主要资源缺口": top_resource,
        "建议礼包": f"钻石补给 + {top_resource}资源包 + 建筑/训练加速道具",
        "运营解释": "低钻石且等级停滞时，玩家缺少突破升级瓶颈的稀缺货币和关键资源，补给应优先降低升级等待时间和资源压力。"
    })
else:
    gift_suggestions.append({
        "触发条件": f"钻石存量 <= {diamond_threshold:.2f}",
        "风险表现": f"低钻石组未来7日流失率为 {low_risk * 100:.2f}%，高钻石组为 {high_risk * 100:.2f}%",
        "主要资源缺口": "钻石",
        "建议礼包": "小额钻石补给包 + 通用资源包 + 加速道具",
        "运营解释": "未检测到足够的等级停滞样本，但低钻石组流失风险更高，应通过钻石和通用成长资源降低流失风险。"
    })

gift_df = pd.DataFrame(gift_suggestions)

gift_path = os.path.join(output_dir, "问题2_1_高流失风险玩家礼包补给建议.csv")
gift_df.to_csv(gift_path, index=False, encoding="utf-8-sig")

print("\n礼包补给建议：")
print(gift_df)

# =========================
# 11. 绘图
# =========================

# 图1：等级阶段与平均等级提升量
plt.figure(figsize=(9, 6))
plt.bar(stage_summary["等级阶段"].astype(str), stage_summary["平均等级提升量"])
plt.title("不同等级阶段的平均等级提升速度", fontsize=15)
plt.xlabel("等级阶段")
plt.ylabel("平均每日等级提升量")
plt.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
fig1_path = os.path.join(output_dir, "图1_不同等级阶段平均等级提升速度.png")
plt.savefig(fig1_path, dpi=300)
plt.show()

# 图2：等级阶段与等级停滞率
plt.figure(figsize=(9, 6))
plt.plot(
    stage_summary["等级阶段"].astype(str),
    stage_summary["等级停滞率"],
    marker="o",
    linewidth=2.2
)
plt.title("不同等级阶段的等级停滞率", fontsize=15)
plt.xlabel("等级阶段")
plt.ylabel("等级停滞率（%）")
plt.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
fig2_path = os.path.join(output_dir, "图2_不同等级阶段等级停滞率.png")
plt.savefig(fig2_path, dpi=300)
plt.show()

# 图3：钻石分箱与未来7日流失率
plt.figure(figsize=(9, 6))
plt.bar(diamond_bin["钻石分箱"].astype(str), diamond_bin["未来7日流失率"])
plt.title("钻石存量分组与未来7日流失率", fontsize=15)
plt.xlabel("钻石存量分组")
plt.ylabel("未来7日流失率（%）")
plt.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
fig3_path = os.path.join(output_dir, "图3_钻石存量分组与未来7日流失率.png")
plt.savefig(fig3_path, dpi=300)
plt.show()

# 图4：资源消耗与等级提升量散点
plt.figure(figsize=(9, 6))
sample_plot = df.sample(min(5000, len(df)), random_state=42)
plt.scatter(
    sample_plot["当日资源消耗总量"],
    sample_plot["等级提升量"],
    alpha=0.35
)
plt.title("每日资源消耗量与等级提升量关系", fontsize=15)
plt.xlabel("当日资源消耗总量")
plt.ylabel("当日等级提升量")
plt.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
fig4_path = os.path.join(output_dir, "图4_资源消耗与等级提升量散点图.png")
plt.savefig(fig4_path, dpi=300)
plt.show()

print("\n生成文件：")
print(daily_model_path)
print(stage_path)
print(corr_path)
print(stuck_path)
print(threshold_path)
print(diamond_bin_path)
print(coef_path)
print(gift_path)
print(fig1_path)
print(fig2_path)
print(fig3_path)
print(fig4_path)

print("\n问题2.1 分析完成！")
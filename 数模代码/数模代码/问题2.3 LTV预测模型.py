import os
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
input_dir = "question2_feature_output"
output_dir = "question2_3_output"
os.makedirs(output_dir, exist_ok=True)

data_path = os.path.join(input_dir, "问题2_玩家级建模宽表.csv")

print("=" * 70)
print("问题2.3：总付费金额回归模型")
print("=" * 70)

# =========================
# 2. 读取玩家级宽表
# =========================
df = pd.read_csv(data_path, encoding="utf-8-sig")
df["玩家ID"] = df["玩家ID"].astype(str)

print(f"读取玩家级宽表：{len(df)} 行，{len(df.columns)} 列")

# =========================
# 3. 目标变量
# =========================
df["总付费金额"] = pd.to_numeric(df["总付费金额"], errors="coerce").fillna(0)
df["log总付费金额"] = np.log1p(df["总付费金额"])

# =========================
# 4. 选择建模特征
# =========================
candidate_features = [
    # 活跃行为
    "登录天数",
    "总在线时长_分钟",
    "日均在线_分钟",
    "平均在线时长_分钟",
    "生命周期天数",

    # 成长特征
    "最高等级",
    "最终等级",
    "总等级提升量",
    "日均等级提升量",
    "最大单日等级提升量",
    "等级停滞天数",
    "等级停滞率",

    # 资源特征
    "总资源消耗",
    "Q2总资源消耗",
    "Q2日均资源消耗",
    "最大单日资源消耗",
    "资源缺口指数",
    "核心卡点停留天数",
    "11-15级_停留天数",
    "16-20级_停留天数",

    # 资源存量风险
    "金币存量均值",
    "金币存量最小值",
    "金币存量中位数",
    "钻石存量均值",
    "钻石存量最小值",
    "钻石存量中位数",
    "是否低钻石风险",

    # 首次付费特征
    "是否付费玩家",
    "首次付费金额",
    "首次付费时等级",
    "首次付费间隔_小时",
    "首次付费生命周期天数",
    "30天内首付后留存天数",
    "是否首日付费",
    "是否前三日付费",
    "是否七日内付费",
    "付费次数"
]

features = [col for col in candidate_features if col in df.columns]

print("\n实际进入模型的特征：")
for col in features:
    print(" -", col)

model_df = df[["玩家ID", "总付费金额", "log总付费金额"] + features].copy()

for col in features:
    model_df[col] = pd.to_numeric(model_df[col], errors="coerce").fillna(0)

# 去除无变化特征
valid_features = []
for col in features:
    if model_df[col].nunique() > 1:
        valid_features.append(col)

features = valid_features

print(f"\n有效建模特征数：{len(features)}")

# 保存建模数据
model_data_path = os.path.join(output_dir, "问题2_3_总付费金额回归建模数据.csv")
model_df.to_csv(model_data_path, index=False, encoding="utf-8-sig")

# =========================
# 5. 划分训练集和测试集
# =========================
X = model_df[features]
y = model_df["log总付费金额"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# =========================
# 6. 模型一：岭回归
# 解释性较强
# =========================
ridge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=1.0))
])

ridge_model.fit(X_train, y_train)
ridge_pred = ridge_model.predict(X_test)

ridge_mae = mean_absolute_error(y_test, ridge_pred)
ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_pred))
ridge_r2 = r2_score(y_test, ridge_pred)

# 提取岭回归系数
ridge_coef = ridge_model.named_steps["ridge"].coef_
ridge_coef_df = pd.DataFrame({
    "特征": features,
    "标准化回归系数": ridge_coef,
    "影响方向": ["正向影响" if c > 0 else "负向影响" for c in ridge_coef]
}).sort_values("标准化回归系数", ascending=False)

ridge_coef_path = os.path.join(output_dir, "问题2_3_岭回归系数.csv")
ridge_coef_df.to_csv(ridge_coef_path, index=False, encoding="utf-8-sig")

# =========================
# 7. 模型二：随机森林回归
# 适合非线性关系，输出特征重要性
# =========================
rf_model = RandomForestRegressor(
    n_estimators=500,
    max_depth=6,
    min_samples_leaf=5,
    random_state=42
)

rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)

importance_df = pd.DataFrame({
    "特征": features,
    "重要性": rf_model.feature_importances_
}).sort_values("重要性", ascending=False)

importance_path = os.path.join(output_dir, "问题2_3_随机森林特征重要性.csv")
importance_df.to_csv(importance_path, index=False, encoding="utf-8-sig")

# =========================
# 8. 模型评估结果
# =========================
eval_df = pd.DataFrame([
    {
        "模型": "岭回归",
        "预测目标": "log总付费金额",
        "MAE": ridge_mae,
        "RMSE": ridge_rmse,
        "R2": ridge_r2
    },
    {
        "模型": "随机森林回归",
        "预测目标": "log总付费金额",
        "MAE": rf_mae,
        "RMSE": rf_rmse,
        "R2": rf_r2
    }
])

eval_path = os.path.join(output_dir, "问题2_3_模型评估结果.csv")
eval_df.to_csv(eval_path, index=False, encoding="utf-8-sig")

print("\n模型评估结果：")
print(eval_df)

print("\n随机森林特征重要性前10：")
print(importance_df.head(10))

print("\n岭回归正向影响前10：")
print(ridge_coef_df.head(10))

# =========================
# 9. 输出全量预测结果
# =========================
df["预测log总付费金额_RF"] = rf_model.predict(df[features])
df["预测总付费金额_RF"] = np.expm1(df["预测log总付费金额_RF"])
df["预测总付费金额_RF"] = df["预测总付费金额_RF"].clip(lower=0)

pred_path = os.path.join(output_dir, "问题2_3_玩家总付费金额预测结果.csv")
df.to_csv(pred_path, index=False, encoding="utf-8-sig")

# =========================
# 10. 绘图：特征重要性
# =========================
top_imp = importance_df.head(12).sort_values("重要性", ascending=True)

plt.figure(figsize=(10, 7))
plt.barh(top_imp["特征"], top_imp["重要性"])
plt.title("影响总付费金额的关键因子：随机森林特征重要性", fontsize=15)
plt.xlabel("特征重要性")
plt.ylabel("特征")
plt.grid(axis="x", linestyle="--", alpha=0.35)
plt.tight_layout()

fig1_path = os.path.join(output_dir, "图1_总付费金额随机森林特征重要性.png")
plt.savefig(fig1_path, dpi=300)
plt.show()

# =========================
# 11. 绘图：实际值 vs 预测值
# =========================
compare_df = pd.DataFrame({
    "实际log总付费金额": y_test.values,
    "预测log总付费金额": rf_pred
})

plt.figure(figsize=(7, 7))
plt.scatter(
    compare_df["实际log总付费金额"],
    compare_df["预测log总付费金额"],
    alpha=0.65
)

min_v = min(compare_df["实际log总付费金额"].min(), compare_df["预测log总付费金额"].min())
max_v = max(compare_df["实际log总付费金额"].max(), compare_df["预测log总付费金额"].max())

plt.plot([min_v, max_v], [min_v, max_v], linestyle="--")

plt.title("总付费金额回归：实际值与预测值对比", fontsize=15)
plt.xlabel("实际 log(1+总付费金额)")
plt.ylabel("预测 log(1+总付费金额)")
plt.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()

fig2_path = os.path.join(output_dir, "图2_总付费金额实际值与预测值对比.png")
plt.savefig(fig2_path, dpi=300)
plt.show()

# =========================
# 12. 绘图：实际总付费金额与预测总付费金额
# =========================
plot_df = df[["总付费金额", "预测总付费金额_RF"]].copy()
plot_df = plot_df.sort_values("总付费金额").reset_index(drop=True)

plt.figure(figsize=(10, 6))
plt.plot(plot_df.index, plot_df["总付费金额"], label="实际总付费金额", linewidth=2)
plt.plot(plot_df.index, plot_df["预测总付费金额_RF"], label="预测总付费金额", linewidth=2, alpha=0.8)

plt.title("玩家总付费金额实际值与预测值排序对比", fontsize=15)
plt.xlabel("玩家样本排序")
plt.ylabel("总付费金额")
plt.grid(True, linestyle="--", alpha=0.35)
plt.legend(frameon=False)
plt.tight_layout()

fig3_path = os.path.join(output_dir, "图3_总付费金额实际与预测排序对比.png")
plt.savefig(fig3_path, dpi=300)
plt.show()

print("\n生成文件：")
print(model_data_path)
print(eval_path)
print(ridge_coef_path)
print(importance_path)
print(pred_path)
print(fig1_path)
print(fig2_path)
print(fig3_path)

print("\n问题2.3 总付费金额回归模型完成！")
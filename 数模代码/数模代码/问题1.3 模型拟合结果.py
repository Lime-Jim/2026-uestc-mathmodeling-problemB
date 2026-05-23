import os
import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
import matplotlib.pyplot as plt

def run_cox_prediction_pipeline():
    print("=" * 60)
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置字体为黑体
    plt.rcParams['axes.unicode_minus'] = False  # 解决坐标轴负号显示问题
    # ---------------------------
    print("=" * 60)
    # 1. 载入我们刚刚洗好的训练集和测试集特征矩阵
    train_path = "dataset_predict_30d.csv"
    test_path = "dataset_test_30d.csv"

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(f"❌ 未能找齐 {train_path} 或 {test_path}，请确保前两步的特征提取脚本已成功运行！")

    print("📂 正在加载训练集与测试集特征矩阵...")
    train_df = pd.read_csv(train_path)

    # 临时补救：如果在训练集里找不到标签，手动从原始信息表里读取
    base_info = pd.read_csv("01_玩家基础信息表.csv")
    # 计算留存天数（参照你第一问的逻辑）
    base_info['预期留存天数_30d'] = (pd.to_datetime(base_info['最后活跃时间']) - pd.to_datetime(
        base_info['注册时间'])).dt.days + 1
    base_info['预期留存天数_30d'] = base_info['预期留存天数_30d'].clip(upper=30)
    test_df = pd.read_csv(test_path)
    train_df = train_df.merge(base_info[['玩家ID', '预期留存天数_30d']], on='玩家ID', how='left')
    # 2. 确定模型自变量（特征列表）
    # 严格排除不需要的玩家ID，以及我们要预测的标签
    feature_cols = [col for col in train_df.columns if col not in ['玩家ID', '预期留存天数_30d']]

    print(f"🎛️ 本次模型训练共引入 {len(feature_cols)} 个核心自变量特征：")
    for idx, col in enumerate(feature_cols, 1):
        print(f"   [{idx}] {col}")

    # ========================================================
    # 核心 A：由于 Cox 模型需要“生存状态(Event)”标签，我们通过规则衍生它
    # ========================================================
    # 在 30 天截断期内，如果玩家的预期留存天数严格小于 30 天，说明我们观察到了他的“流失(死亡)”事件，即 event = 1
    # 如果他活到了 30 天，说明他在观察期内还活着（右删失数据），即 event = 0
    train_model_data = train_df[feature_cols + ['预期留存天数_30d']].copy()
    train_model_data['is_churned'] = (train_model_data['预期留存天数_30d'] < 30).astype(int)

    # ========================================================
    # 核心 B：拟合 CoxPH 模型
    # ========================================================
    print("\n⏳ 正在训练 Cox 比例风险回归模型 (Lifelines) ...")
    # penalizer 用于加入 L2 正则化，防止特征间多重共线性导致模型崩塌
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(
        train_model_data,
        duration_col='预期留存天数_30d',
        event_col='is_churned'
    )
    plt.figure(figsize=(10, 8))
    ax = plt.subplot(111)

    # 2. 绘制特征系数图
    cph.plot(ax=ax)
    plt.title("特征权重分析：各行为维度对玩家留存的影响", fontsize=16)
    plt.xlabel("对数风险比 (log-hazard ratio)", fontsize=12)

    # 3. 核心：在图中圈出关键特征
    # 自动寻找对应特征的 Y 轴位置 (cph.plot 默认按 covariate 顺序排列)
    features_to_highlight = ['3d_等级升级速度', '3d_登录天数']

    # 获取 Y 轴的刻度标签
    labels = [label.get_text() for label in ax.get_yticklabels()]

    for feature in features_to_highlight:
        if feature in labels:
            idx = labels.index(feature)
            # 在该行画一个红色的矩形框
            # y轴坐标为 idx，宽度和高度根据数据范围调整
            rect = plt.Rectangle((-0.8, idx - 0.4), 0.5, 0.8,
                                 fill=False, color='red', linewidth=2, linestyle='--')
            ax.add_patch(rect)

    plt.tight_layout()
    plt.savefig("feature_importance_highlight.png", dpi=300)
    plt.show()
    # 打印模型训练集内部的评估表现
    print("📊 模型拟合完毕！")
    cph.print_summary()  # 打印系数、显著性 p 值等

    # ========================================================
    # 核心 C：对 1000 个测试集用户进行“预期寿命(留存天数)”预测
    # ========================================================
    print("\n🔮 正在对 1000 个测试集互斥用户进行长线生存曲线外推...")
    test_features = test_df[feature_cols].copy()

    # 预测测试集用户在 Day 1 到 Day 30 的条件生存概率矩阵
    # 矩阵形状为 (30, 1000)，每一列代表一个玩家
    survival_probs = cph.predict_survival_function(test_features)

    # 根据生存概率矩阵，计算每个玩家的【期望生存天数】（即生存曲线下方的面积积分）
    #
    # 替换为积分计算
    times = survival_probs.index.values
    predicted_lifespans = np.trapz(survival_probs.values, times, axis=0)

    # 鲁棒性修正：寿命严格限制在 1 到 30 天之间
    predicted_lifespans = np.clip(predicted_lifespans, 1.0, 30.0)

    # ========================================================
    # 核心 D：组装并导出 1.3 问的最终预测结果
    # ========================================================
    submission = pd.DataFrame({
        '玩家ID': test_df['玩家ID'],
        '预测预期留存天数_30d': np.round(predicted_lifespans, 2)  # 保留两位小数
    })

    output_submission_path = "submission_question_1_3.csv"
    submission.to_csv(output_submission_path, index=False, encoding="utf-8-sig")

    print("-" * 60)
    print(f"🎉 恭喜！第 1.3 问的寿命预测已全部完成！")
    print(f"📁 最终交差/提交文件已保存在: {output_submission_path}")
    print(f"👥 预测样本数: {len(submission)} 行")
    print(f"💡 预测结果摘要（前 5 行）：")
    print(submission.head(5))
    print("-" * 60)


if __name__ == "__main__":
    # 如果没安装 lifelines 库，请先在终端运行: pip install lifelines
    try:
        run_cox_prediction_pipeline()
    except ModuleNotFoundError:
        print("❌ 检测到未安装 lifelines 库，请在控制台运行：pip install lifelines 后再执行本脚本。")
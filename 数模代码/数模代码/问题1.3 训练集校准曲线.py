import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- 全局配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def run_professional_analysis(info_path="01_玩家基础信息表.csv", feature_path="dataset_predict_30d.csv"):
    # 1. 数据准备
    df_info = pd.read_csv(info_path)
    df_info['真实留存天数'] = (pd.to_datetime(df_info['最后活跃时间']) - pd.to_datetime(
        df_info['注册时间'])).dt.days + 1
    df_info['真实留存天数'] = df_info['真实留存天数'].clip(upper=30)

    df_feat = pd.read_csv(feature_path)
    df = df_feat.merge(df_info[['玩家ID', '真实留存天数']], on='玩家ID', how='inner')

    feature_cols = [col for col in df.columns if col not in ['玩家ID', '真实留存天数']]
    df['is_churned'] = (df['真实留存天数'] < 30).astype(int)

    # 2. 拟合模型
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df[feature_cols + ['真实留存天数', 'is_churned']], duration_col='真实留存天数', event_col='is_churned')

    # 3. 关键改进：积分求期望寿命 (Survival Expectation Calculation)
    survival_probs = cph.predict_survival_function(df[feature_cols])
    times = survival_probs.index.values  # 获取生存函数的时间轴
    expected_days = np.trapz(survival_probs.values, times, axis=0)  # 积分计算期望
    df['预测留存天数'] = np.clip(expected_days, 1.0, 30.0)

    # 4. 输出评估指标 (Regression Metrics)
    mae = mean_absolute_error(df['真实留存天数'], df['预测留存天数'])
    rmse = np.sqrt(mean_squared_error(df['真实留存天数'], df['预测留存天数']))
    r2 = r2_score(df['真实留存天数'], df['预测留存天数'])

    print(f"--- 模型评估指标 ---")
    print(f"MAE: {mae:.2f} 天")
    print(f"RMSE: {rmse:.2f} 天")
    print(f"R²: {r2:.4f}")

    # 5. 生成专业的分箱校准曲线 (Calibration Curve)
    df['bin'] = pd.qcut(df['预测留存天数'], q=10, duplicates='drop')
    calib = df.groupby('bin', observed=True).agg({'预测留存天数': 'mean', '真实留存天数': 'mean'})

    plt.figure(figsize=(8, 8))
    plt.plot(calib['预测留存天数'], calib['真实留存天数'], 'o-', label="模型校准表现", color='royalblue', linewidth=2)
    plt.plot([1, 30], [1, 30], 'r--', label="完美校准线 (y=x)", linewidth=2)
    plt.title("生存模型：分箱校准曲线 (Calibration Curve)", fontsize=16)
    plt.xlabel("预期留存天数 (Expected)", fontsize=14)
    plt.ylabel("实际观测天数 (Observed)", fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()


if __name__ == "__main__":
    run_professional_analysis()
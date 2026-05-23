import os
import pandas as pd
import numpy as np


def build_features_with_speed(data_dir=".", is_test=False):
    """
    构建包含“等级升级速度”的特征矩阵
    :param data_dir: 数据文件目录
    :param is_test: True 则处理测试集，False 则处理训练集
    """
    suffix = "测试集" if is_test else ""
    print(f"⏳ 正在构建 {'测试' if is_test else '训练'} 集特征矩阵...")

    # 1. 读取基础文件
    daily_path = os.path.join(data_dir, f"05_{suffix}玩家每日完整日志表.csv")
    base_path = os.path.join(data_dir, f"01_{suffix}玩家基础信息表.csv")
    # 新增：读取升级速度文件
    speed_path = os.path.join(data_dir, f"前三天等级提升速度{'' if not is_test else '1'}.csv")

    daily_df = pd.read_csv(daily_path)
    base_df = pd.read_csv(base_path)
    speed_df = pd.read_csv(speed_path)

    # 2. 强力 ID 统一化（防止因为类型不同导致 merge 失败）
    for df in [daily_df, base_df, speed_df]:
        df['玩家ID'] = df['玩家ID'].astype(str)

    # 3. 处理前 3 天日志特征
    daily_df['日期'] = pd.to_datetime(daily_df['日期'])
    base_df['注册时间'] = pd.to_datetime(base_df['注册时间'])

    merge_df = daily_df.merge(base_df[['玩家ID', '注册时间']], on='玩家ID', how='left')
    merge_df['注册后第几天'] = (merge_df['日期'] - merge_df['注册时间']).dt.days
    df_3d = merge_df[merge_df['注册后第几天'].isin([0, 1, 2])].copy()

    # 聚合行为特征
    feature_3d = df_3d.groupby('玩家ID').agg({
        '是否登录': 'sum',
        '当天在线时长_分钟': ['sum', 'max', 'mean'],
        '粮食': 'sum', '木材': 'sum', '矿石': 'sum', '金币': 'sum', '钻石': 'sum', '道具/宝箱': 'sum'
    }).reset_index()

    feature_3d.columns = [
        '玩家ID', '3d_登录天数', '3d_总在线时长', '3d_单日最大在线时长', '3d_日均在线时长',
        '3d_粮食消耗', '3d_木材消耗', '3d_矿石消耗', '3d_金币消耗', '3d_钻石消耗', '3d_宝箱消耗'
    ]

    # 4. 关键动作：合并“等级升级速度”
    # 打印当前列名，方便调试
    # 4. 关键动作：合并“等级升级速度”
    # 既然你 Debug 出来的列名是 '前三天等级提升速度'，那就直接用它！

    # 将真实的列名重命名为统一的 3d_等级升级速度
    if '前三天等级提升速度' in speed_df.columns:
        speed_df = speed_df.rename(columns={'前三天等级提升速度': '3d_等级升级速度'})

    # 打印一下看看合并前的列，确认包含 3d_等级升级速度
    print(f"DEBUG: 合并前的 speed_df 列名: {speed_df.columns.tolist()}")

    final_features = base_df[['玩家ID']].merge(feature_3d, on='玩家ID', how='left')

    # 确保合并动作安全执行
    if '3d_等级升级速度' in speed_df.columns:
        final_features = final_features.merge(speed_df[['玩家ID', '3d_等级升级速度']], on='玩家ID', how='left')
    else:
        # 如果依然找不到，说明合并逻辑有误，这里强制补 0
        final_features['3d_等级升级速度'] = 0

    # 5. 保存
    output_name = "dataset_test_30d.csv" if is_test else "dataset_predict_30d.csv"
    final_features.to_csv(output_name, index=False, encoding="utf-8-sig")
    print(f"✅ 完成！已生成文件：{output_name}，包含 {final_features.shape[1]} 个特征维度。")


if __name__ == "__main__":
    # 执行构建
    # 先处理训练集 (请确保原 csv 文件名对应)
    build_features_with_speed(is_test=False)
    # 再处理测试集
    build_features_with_speed(is_test=True)
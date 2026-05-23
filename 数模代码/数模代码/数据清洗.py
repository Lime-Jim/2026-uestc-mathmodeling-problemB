"""
SLG 游戏数学建模数据清洗脚本 - 适配竞赛数据版本
原始数据：pickdata1.csv, pickdata2.csv, pick_stat1.csv, pick_stat2.csv
输出：4张清洗后的表 + 特征表 + 任务数据集
"""

import os
import gc
import pandas as pd
import numpy as np


class SLGBigDataCleaner:
    """
    适配竞赛数据：
    - pickdata1.csv: 状态数据（等级、资源变化）
    - pickdata2.csv: 行为数据（登录、付费事件）
    - pick_stat1.csv: 状态统计（用户列表+记录数）
    - pick_stat2.csv: 行为统计（用户列表+记录数）
    """

    def __init__(
        self,
        state_data_path,
        behavior_data_path,
        stat1_path,
        stat2_path,
        output_dir="clean_output",
        chunksize=100000,
        encoding="utf-8-sig"
    ):
        self.state_data_path = state_data_path
        self.behavior_data_path = behavior_data_path
        self.stat1_path = stat1_path
        self.stat2_path = stat2_path
        self.output_dir = output_dir
        self.chunksize = chunksize
        self.encoding = encoding

        os.makedirs(self.output_dir, exist_ok=True)

    def _out(self, filename):
        return os.path.join(self.output_dir, filename)

    def _normalize_columns(self, df):
        df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]
        return df

    def _safe_read_csv_chunks(self, path):
        return pd.read_csv(
            path,
            chunksize=self.chunksize,
            encoding=self.encoding,
            low_memory=False
        )

    def _append_csv(self, df, path, first_write):
        df.to_csv(
            path,
            mode="w" if first_write else "a",
            index=False,
            header=first_write,
            encoding="utf-8-sig"
        )

    def _print_done(self, name, path):
        print(f"✅ {name} 已完成：{path}")

    def _try_read_full(self, path):
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)

    # =========================
    # 1. 获取完整用户列表
    # =========================

    def get_user_list(self):
        """从统计文件获取完整用户列表"""
        print("正在读取用户列表...")
        
        stat1 = pd.read_csv(self.stat1_path, encoding=self.encoding)
        stat2 = pd.read_csv(self.stat2_path, encoding=self.encoding)
        
        all_users = set(stat1['account_id'].values) | set(stat2['account_id'].values)
        all_users = sorted(list(all_users))
        
        state_dict = dict(zip(stat1['account_id'], stat1['count']))
        behavior_dict = dict(zip(stat2['account_id'], stat2['count']))
        
        records = []
        for uid in all_users:
            records.append({
                'account_id': uid,
                'state_count': state_dict.get(uid, 0),
                'behavior_count': behavior_dict.get(uid, 0)
            })
        
        user_list = pd.DataFrame(records)
        user_list['has_behavior'] = (user_list['behavior_count'] > 0).astype(int)
        
        user_list.to_csv(self._out("00_用户列表.csv"), index=False, encoding="utf-8-sig")
        print(f"✅ 用户列表: {len(user_list)} 个用户")
        print(f"   有行为用户: {user_list['has_behavior'].sum()}")
        return user_list

    # =========================
    # 2. 清洗并生成【玩家基础信息表】
    # =========================

    def clean_player_base(self):
        """从状态数据中提取玩家基础信息"""
        out_path = self._out("01_玩家基础信息表.csv")
        user_stats = {}
        
        print("正在处理状态数据，提取玩家基础信息...")
        
        for chunk_idx, chunk in enumerate(self._safe_read_csv_chunks(self.state_data_path)):
            if chunk_idx % 10 == 0:
                print(f"   处理第 {chunk_idx} 块...")
            
            chunk = self._normalize_columns(chunk)
            
            if 'account_id' not in chunk.columns:
                continue
            
            if 'dt' in chunk.columns:
                chunk['date'] = pd.to_datetime(chunk['dt'], errors='coerce').dt.date
            
            if 'date' not in chunk.columns:
                continue
            
            for _, row in chunk.iterrows():
                aid = row['account_id']
                if pd.isna(aid):
                    continue
                
                date = row['date']
                if pd.isna(date):
                    continue
                
                level = row.get('current_level', 0)
                if pd.isna(level):
                    level = 0
                
                if aid not in user_stats:
                    user_stats[aid] = {
                        'first_date': date,
                        'last_date': date,
                        'max_level': level,
                        'final_level': level,
                        'active_days': set()
                    }
                else:
                    if date < user_stats[aid]['first_date']:
                        user_stats[aid]['first_date'] = date
                    if date > user_stats[aid]['last_date']:
                        user_stats[aid]['last_date'] = date
                        user_stats[aid]['final_level'] = level
                    if level > user_stats[aid]['max_level']:
                        user_stats[aid]['max_level'] = level
                
                user_stats[aid]['active_days'].add(date)
            
            del chunk
            gc.collect()
        
        records = []
        for aid, stats in user_stats.items():
            records.append({
                '玩家ID': aid,
                '注册时间': stats['first_date'],
                '最后活跃时间': stats['last_date'],
                '最高等级': stats['max_level'],
                '最终等级': stats['final_level'],
                '活跃天数': len(stats['active_days'])
            })
        
        df = pd.DataFrame(records)
        
        print("   补充付费信息...")
        behavior_df = pd.read_csv(self.behavior_data_path, encoding=self.encoding, low_memory=False)
        if 'total_pay' in behavior_df.columns:
            pay_sum = behavior_df.groupby('account_id')['total_pay'].max()
            df['总付费金额'] = df['玩家ID'].map(pay_sum).fillna(0)
            df['是否付费'] = (df['总付费金额'] > 0).astype(int)
        else:
            df['总付费金额'] = 0
            df['是否付费'] = 0
        
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        self._print_done("玩家基础信息表", out_path)
        return out_path

    # =========================
    # 3. 清洗并生成【玩家登录日志表】
    # =========================

    def clean_login_log(self):
        """从行为数据中提取登录日志"""
        out_path = self._out("02_玩家登录日志表.csv")
        temp_path = self._out("_temp_login.csv")
        first = True
        
        print("正在处理行为数据，提取登录日志...")
        
        for chunk_idx, chunk in enumerate(self._safe_read_csv_chunks(self.behavior_data_path)):
            if chunk_idx % 10 == 0:
                print(f"   处理第 {chunk_idx} 块...")
            
            chunk = self._normalize_columns(chunk)
            
            if 'account_id' not in chunk.columns:
                continue
            
            login_data = None
            if 'event' in chunk.columns:
                login_mask = chunk['event'].astype(str).str.lower().str.contains('login|enter|start|online', na=False)
                login_data = chunk[login_mask].copy()
            
            if login_data is None or len(login_data) == 0:
                if 'duration_times' in chunk.columns:
                    login_data = chunk[chunk['duration_times'] > 0].copy()
            
            if login_data is None or len(login_data) == 0:
                continue
            
            result = pd.DataFrame()
            result['玩家ID'] = login_data['account_id'].astype(str)
            
            if 'dt' in login_data.columns:
                result['登录日期'] = pd.to_datetime(login_data['dt'], errors='coerce').dt.date
            
            if 'duration_times' in login_data.columns:
                result['当天在线时长_秒'] = pd.to_numeric(login_data['duration_times'], errors='coerce').fillna(0)
            else:
                result['当天在线时长_秒'] = 0
            
            result = result.dropna(subset=['玩家ID', '登录日期'])
            
            if len(result) == 0:
                continue
            
            daily = result.groupby(['玩家ID', '登录日期'], as_index=False).agg({
                '当天在线时长_秒': 'sum'
            })
            daily['当天在线时长_分钟'] = daily['当天在线时长_秒'] / 60
            daily = daily.drop('当天在线时长_秒', axis=1)
            
            self._append_csv(daily, temp_path, first)
            first = False
            
            del chunk, login_data, result, daily
            gc.collect()
        
        if os.path.exists(temp_path):
            final = self._try_read_full(temp_path)
            final = final.groupby(['玩家ID', '登录日期'], as_index=False).agg({
                '当天在线时长_分钟': 'sum'
            })
            final.to_csv(out_path, index=False, encoding="utf-8-sig")
            os.remove(temp_path)
            print(f"   生成 {len(final)} 条登录记录")
        
        self._print_done("玩家登录日志表", out_path)
        return out_path

    # =========================
    # 4. 清洗并生成【玩家付费流水表】
    # =========================

    def clean_payment_log(self):
        """从行为数据中提取付费流水"""
        out_path = self._out("03_玩家付费流水表.csv")
        temp_path = self._out("_temp_payment.csv")
        first = True
        
        print("正在处理行为数据，提取付费流水...")
        
        for chunk_idx, chunk in enumerate(self._safe_read_csv_chunks(self.behavior_data_path)):
            if chunk_idx % 10 == 0:
                print(f"   处理第 {chunk_idx} 块...")
            
            chunk = self._normalize_columns(chunk)
            
            if 'account_id' not in chunk.columns:
                continue
            
            payment_data = None
            
            if 'total_pay' in chunk.columns:
                payment_data = chunk[chunk['total_pay'] > 0].copy()
            elif 'event' in chunk.columns:
                payment_mask = chunk['event'].astype(str).str.lower().str.contains('pay|recharge|purchase|buy', na=False)
                payment_data = chunk[payment_mask].copy()
            
            if payment_data is None or len(payment_data) == 0:
                continue
            
            result = pd.DataFrame()
            result['玩家ID'] = payment_data['account_id'].astype(str)
            
            if 'dt' in payment_data.columns:
                result['付费时间'] = payment_data['dt']
            
            if 'total_pay' in payment_data.columns:
                result['付费金额'] = pd.to_numeric(payment_data['total_pay'], errors='coerce').fillna(0)
            else:
                result['付费金额'] = 1
            
            if 'event_data' in payment_data.columns:
                result['购买商品类型'] = payment_data['event_data'].fillna('unknown').astype(str)
            else:
                result['购买商品类型'] = 'unknown'
            
            result = result.dropna(subset=['玩家ID'])
            
            if len(result) == 0:
                continue
            
            self._append_csv(result, temp_path, first)
            first = False
            
            del chunk, payment_data, result
            gc.collect()
        
        if os.path.exists(temp_path):
            final = self._try_read_full(temp_path)
            final = final.drop_duplicates()
            final.to_csv(out_path, index=False, encoding="utf-8-sig")
            os.remove(temp_path)
            print(f"   生成 {len(final)} 条付费记录")
            print(f"   总付费金额: {final['付费金额'].sum():.2f}")
        
        self._print_done("玩家付费流水表", out_path)
        return out_path

    # =========================
    # 5. 清洗并生成【游戏资源消耗表】
    # =========================

    def clean_resource_log(self):
        """从状态数据中提取资源消耗（适配实际数据格式）"""
        out_path = self._out("04_游戏资源消耗表.csv")
        temp_path = self._out("_temp_resource.csv")
        first = True

        # 映射词典：增加了对宝箱和碎片的匹配
        resource_mapping = {
            '粮食': ['grain', '粮食', 'food'],
            '木材': ['wood', '木材', 'timber'],
            '矿石': ['ore', '矿石', '石油', 'oil', 'stone'],
            '金币': ['gold', '金币', 'coin'],
            '钻石': ['diamond', '钻石', 'gem'],
            '道具/宝箱': ['宝箱', '碎片', '装饰物']
        }

        print("正在处理状态数据，提取资源消耗...")

        for chunk_idx, chunk in enumerate(self._safe_read_csv_chunks(self.state_data_path)):
            if chunk_idx % 10 == 0:
                print(f"   处理第 {chunk_idx} 块...")

            chunk = self._normalize_columns(chunk)

            # 校验关键列
            if 'account_id' not in chunk.columns or 'change_num' not in chunk.columns:
                continue

            # 1. 提取非零变动
            consume_data = chunk[chunk['change_num'] != 0].copy()

            # 2. 筛选消耗行为 (根据你的样本数据，reduce 即为消耗)
            if 'change_type' in consume_data.columns:
                consume_data = consume_data[consume_data['change_type'] == 'reduce']

            if len(consume_data) == 0:
                continue

            # 3. 标准化数值和日期
            consume_data['change_num'] = consume_data['change_num'].abs()
            consume_data['日期'] = pd.to_datetime(consume_data['dt'], errors='coerce').dt.date

            # 4. 资源名称映射
            if 'resource_name' in consume_data.columns:
                consume_data['资源类型'] = consume_data['resource_name'].str.lower().fillna('其他')
                for cn, keywords in resource_mapping.items():
                    mask = consume_data['资源类型'].str.contains('|'.join(keywords), na=False)
                    consume_data.loc[mask, '资源类型'] = cn
                # 剔除未匹配到映射的记录（可选，如果想保留所有，可以去掉这行）
                consume_data = consume_data[consume_data['资源类型'].isin(resource_mapping.keys())]
            else:
                continue

            # 5. 数据透视聚合
            pivot = consume_data.pivot_table(
                index=['account_id', '日期'],
                columns='资源类型',
                values='change_num',
                aggfunc='sum',
                fill_value=0
            ).reset_index()

            pivot['玩家ID'] = pivot['account_id'].astype(str)

            # 6. 补齐列，确保后续 merge 不报错
            all_cols = ['玩家ID', '日期'] + list(resource_mapping.keys())
            for col in all_cols:
                if col not in pivot.columns:
                    pivot[col] = 0

            self._append_csv(pivot[all_cols], temp_path, first)
            first = False

            del chunk, consume_data, pivot
            gc.collect()

        # 7. 最终合并生成
        if os.path.exists(temp_path):
            final = self._try_read_full(temp_path)
            # 按照日期和玩家聚合
            final = final.groupby(['玩家ID', '日期'], as_index=False).sum()
            final.to_csv(out_path, index=False, encoding="utf-8-sig")
            os.remove(temp_path)
            print(f"   生成 {len(final)} 条资源消耗记录")

        self._print_done("游戏资源消耗表", out_path)
        return out_path

    # =========================
    # 6. 构建玩家特征表（宽表）
    # =========================
    def build_user_feature_table(self):
        """将4张表合并成一张宽表"""
        
        out_path = self._out("05_玩家特征宽表.csv")
        daily_out_path = self._out("05_玩家每日完整日志表.csv")
        
        print("正在构建玩家特征宽表...")
        
        base = pd.read_csv(self._out("01_玩家基础信息表.csv"), encoding="utf-8-sig")
        base['玩家ID'] = base['玩家ID'].astype(str)

        # =========================
        # 缺失日期补齐：生成每个玩家从注册时间到最后活跃时间的完整日期范围
        # =========================
        print("   正在补齐玩家缺失日期...")
        date_base = base[['玩家ID', '注册时间', '最后活跃时间']].copy()
        date_base['注册时间'] = pd.to_datetime(date_base['注册时间'], errors='coerce')
        date_base['最后活跃时间'] = pd.to_datetime(date_base['最后活跃时间'], errors='coerce')
        date_base = date_base.dropna(subset=['注册时间', '最后活跃时间'])
        date_base.loc[date_base['最后活跃时间'] < date_base['注册时间'], '最后活跃时间'] = date_base['注册时间']

        date_records = []
        for _, row in date_base.iterrows():
            for day in pd.date_range(row['注册时间'], row['最后活跃时间'], freq='D'):
                date_records.append({
                    '玩家ID': row['玩家ID'],
                    '日期': day.date()
                })

        if len(date_records) > 0:
            daily_full = pd.DataFrame(date_records)
        else:
            daily_full = pd.DataFrame(columns=['玩家ID', '日期'])

        # 登录日志
        login_path = self._out("02_玩家登录日志表.csv")
        if os.path.exists(login_path):
            login = pd.read_csv(login_path, encoding="utf-8-sig")
            if len(login) > 0:
                login['玩家ID'] = login['玩家ID'].astype(str)
                login['日期'] = pd.to_datetime(login['登录日期'], errors='coerce').dt.date
                login['是否登录'] = 1
                login_daily = login[['玩家ID', '日期', '当天在线时长_分钟', '是否登录']].dropna(subset=['玩家ID', '日期'])
                daily_full = daily_full.merge(login_daily, on=['玩家ID', '日期'], how='left')
            else:
                daily_full['当天在线时长_分钟'] = 0
                daily_full['是否登录'] = 0
        else:
            daily_full['当天在线时长_分钟'] = 0
            daily_full['是否登录'] = 0

        if '当天在线时长_分钟' not in daily_full.columns:
            daily_full['当天在线时长_分钟'] = 0
        if '是否登录' not in daily_full.columns:
            daily_full['是否登录'] = 0
        daily_full['当天在线时长_分钟'] = pd.to_numeric(daily_full['当天在线时长_分钟'], errors='coerce').fillna(0)
        daily_full['是否登录'] = pd.to_numeric(daily_full['是否登录'], errors='coerce').fillna(0).astype(int)

        # 资源日志
        resource_path = self._out("04_游戏资源消耗表.csv")
        # 在 build_user_feature_table 方法中找到这一行并修改：
        resource_cols = ['粮食', '木材', '矿石', '金币', '钻石', '道具/宝箱']
        if os.path.exists(resource_path):
            resource = pd.read_csv(resource_path, encoding="utf-8-sig")
            if len(resource) > 0:
                resource['玩家ID'] = resource['玩家ID'].astype(str)
                resource['日期'] = pd.to_datetime(resource['日期'], errors='coerce').dt.date
                for col in resource_cols:
                    if col not in resource.columns:
                        resource[col] = 0
                resource_daily = resource[['玩家ID', '日期'] + resource_cols].dropna(subset=['玩家ID', '日期'])
                daily_full = daily_full.merge(resource_daily, on=['玩家ID', '日期'], how='left')
            else:
                for col in resource_cols:
                    daily_full[col] = 0
        else:
            for col in resource_cols:
                daily_full[col] = 0

        for col in resource_cols:
            if col not in daily_full.columns:
                daily_full[col] = 0
            daily_full[col] = pd.to_numeric(daily_full[col], errors='coerce').fillna(0)

        daily_full = daily_full.sort_values(['玩家ID', '日期']).reset_index(drop=True)
        daily_full.to_csv(daily_out_path, index=False, encoding="utf-8-sig")
        print(f"   缺失日期补齐完成：{len(daily_full)} 条玩家-日期记录")
        
        # 登录特征
        if len(daily_full) > 0:
            login_feature = daily_full.groupby('玩家ID').agg({
                '是否登录': 'sum',
                '日期': ['min', 'max'],
                '当天在线时长_分钟': ['sum', 'mean']
            }).reset_index()
            login_feature.columns = ['玩家ID', '登录天数', '首次登录', '最后登录', '总在线时长_分钟', '平均在线时长_分钟']
        else:
            login_feature = pd.DataFrame({'玩家ID': base['玩家ID'], '登录天数': 0, '总在线时长_分钟': 0})
        
        # 付费特征
        payment_path = self._out("03_玩家付费流水表.csv")
        if os.path.exists(payment_path):
            payment = pd.read_csv(payment_path, encoding="utf-8-sig")
            if len(payment) > 0:
                payment['玩家ID'] = payment['玩家ID'].astype(str)
                # 使用 max 取该玩家在日志中出现过的最大值，即为历史总充值
                payment_feature = payment.groupby('玩家ID').agg({
                    '付费金额': ['max', 'count']
                }).reset_index()
                # 展平列名：max 对应 '总付费金额'，count 对应 '付费流水记录数'
                payment_feature.columns = ['玩家ID', '总付费金额', '付费记录数']
            else:
                payment_feature = pd.DataFrame({'玩家ID': base['玩家ID'], '总付费金额': 0, '付费记录数': 0})
        else:
            payment_feature = pd.DataFrame({'玩家ID': base['玩家ID'], '总付费金额': 0, '付费记录数': 0})
        
        # 资源特征
        if len(daily_full) > 0:
            resource_feature = daily_full.groupby('玩家ID')[resource_cols].sum().reset_index()
            resource_feature['总资源消耗'] = resource_feature[resource_cols].sum(axis=1)
        else:
            resource_feature = pd.DataFrame({'玩家ID': base['玩家ID'], '总资源消耗': 0})
        
        # 合并
        feature = base.merge(login_feature, on='玩家ID', how='left')
        feature = feature.merge(payment_feature, on='玩家ID', how='left')
        feature = feature.merge(resource_feature, on='玩家ID', how='left')
        
        # 填充缺失
        numeric_cols = feature.select_dtypes(include=[np.number]).columns
        feature[numeric_cols] = feature[numeric_cols].fillna(0)
        
        # 衍生特征
        feature['生命周期天数'] = (pd.to_datetime(feature['最后活跃时间']) - pd.to_datetime(feature['注册时间'])).dt.days + 1
        feature['生命周期天数'] = feature['生命周期天数'].fillna(0).clip(lower=0)
        
        feature['日均在线_分钟'] = feature['总在线时长_分钟'] / feature['登录天数'].replace(0, 1)
        feature['日均资源消耗'] = feature['总资源消耗'] / feature['登录天数'].replace(0, 1)
        
        # ========== 用户分层 - 修复列名问题 ==========
        # 查找正确的付费金额列名
        pay_col = None
        for col in feature.columns:
            if '总付费金额' in col:
                pay_col = col
                break
        
        if pay_col is None:
            # 如果找不到，尝试用 '总付费金额' 直接访问
            pay_col = '总付费金额'
        
        feature['用户分层'] = '低活跃'
        feature.loc[feature['登录天数'] >= 3, '用户分层'] = '浅度活跃'
        feature.loc[feature['登录天数'] >= 7, '用户分层'] = '中度活跃'
        
        # 使用找到的列名
        if pay_col in feature.columns:
            feature.loc[feature[pay_col] > 0, '用户分层'] = '付费玩家'
        else:
            print(f"   ⚠️ 警告：付费金额列 '{pay_col}' 不存在，可用列: {feature.columns.tolist()[:8]}")
        
        feature.loc[feature['登录天数'] >= 21, '用户分层'] = '核心玩家'
        
        feature.to_csv(out_path, index=False, encoding="utf-8-sig")
        self._print_done("玩家特征宽表", out_path)
        return out_path
   

    # =========================
    # 7. 生成任务数据集
    # =========================

    def build_task_datasets(self):
        """生成三个任务的数据集"""
        
        feature_path = self._out("05_玩家特征宽表.csv")
        if not os.path.exists(feature_path):
            print("⚠️ 特征宽表不存在，先构建...")
            self.build_user_feature_table()
        
        feature = pd.read_csv(feature_path, encoding="utf-8-sig")
        
        # 查看实际列名，调试用
        print(f"   实际列名: {feature.columns.tolist()[:10]}...")
        
        # 流失预测数据集 - 使用实际存在的列名
        churn_cols = []
        for col in ['玩家ID', '登录天数', '总在线时长_分钟', '总付费金额', '最高等级', '生命周期天数', '总资源消耗', '用户分层']:
            if col in feature.columns:
                churn_cols.append(col)
            else:
                print(f"   ⚠️ 列 '{col}' 不存在，跳过")
        
        if len(churn_cols) > 0:
            churn = feature[churn_cols].copy()
            churn.to_csv(self._out("dataset_churn.csv"), index=False, encoding="utf-8-sig")
            print(f"   ✅ dataset_churn.csv 已生成 ({len(churn_cols)} 列)")
        
        # 付费分析数据集
        pay = feature[feature['登录天数'] > 0].copy()
        pay.to_csv(self._out("dataset_pay.csv"), index=False, encoding="utf-8-sig")
        print(f"   ✅ dataset_pay.csv 已生成 ({len(pay)} 行)")
        
        # 策略数据集
        strategy = feature[feature['登录天数'] > 0].copy()
        strategy.to_csv(self._out("dataset_strategy.csv"), index=False, encoding="utf-8-sig")
        print(f"   ✅ dataset_strategy.csv 已生成 ({len(strategy)} 行)")
        
        print("✅ 三个任务数据集已生成")

    # =========================
    # 一键运行
    # =========================

    def diagnose_resource_data(self):
        """诊断每日日志表中资源消耗是否为零"""
        path = self._out("05_玩家每日完整日志表.csv")
        if not os.path.exists(path):
            print("⚠️ 诊断失败：文件不存在")
            return

        print("\n" + "=" * 30)
        print("🔍 开始资源数据诊断...")
        df = pd.read_csv(path, encoding="utf-8-sig")
        resource_cols = ['粮食', '木材', '矿石', '金币', '钻石']

        # 统计非零数据
        for col in resource_cols:
            if col in df.columns:
                non_zero = (df[col] != 0).sum()
                print(f"列 '{col}'：非零行数 {non_zero} / 总行数 {len(df)}")
            else:
                print(f"列 '{col}' 不存在于表中！")

        # 检查是否完全无数据
        if df[resource_cols].sum().sum() == 0:
            print("\n❌ 诊断结果：资源列全为 0。")
            print(
                "建议：检查 pickdata1.csv 中是否确实有消耗记录，或检查 clean_resource_log 方法中的 resource_mapping 词典是否匹配正确。")
        else:
            print("\n✅ 诊断结果：检测到资源消耗记录。")
        print("=" * 30 + "\n")

    def run_all(self):
        print("="*60)
        print("SLG 游戏数据清洗开始")
        print("="*60)
        
        self.get_user_list()
        self.clean_player_base()
        self.clean_login_log()
        self.clean_payment_log()
        self.clean_resource_log()
        self.build_user_feature_table()
        self.build_task_datasets()
        self.diagnose_resource_data()
        print("\n" + "="*60)
        print("🎯 全部完成！")
        print(f"📁 输出目录: {self.output_dir}")
        print("="*60)



if __name__ == "__main__":
        # 实例化类
    cleaner = SLGBigDataCleaner(
        state_data_path="pickdata1.csv",
        behavior_data_path="pickdata2.csv",
        stat1_path="pick_stat1.csv",
        stat2_path="pick_stat2.csv"
    )
    # 调用方法
    cleaner.run_all()

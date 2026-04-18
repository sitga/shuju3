"""
社区医院慢性病随访数据分析系统
功能：模拟高血压、糖尿病患者随访数据，进行数据清洗、统计分析和可视化
作者：AI Assistant
日期：2026-04-18
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 数据生成模块 ====================

def generate_patient_data(n_patients=5000, n_records=60000):
    """
    模拟患者随访数据
    
    参数:
        n_patients: 患者数量
        n_records: 随访记录总数
    
    返回:
        DataFrame: 包含随访记录的数据框
    """
    print("正在生成模拟数据...")
    
    # 定义疾病类型
    disease_types = ['高血压', '糖尿病']
    
    # 生成患者基础信息
    patient_ids = list(range(1, n_patients + 1))
    
    # 为每个患者分配疾病类型（部分患者可能同时患有两种疾病）
    patient_diseases = {}
    for pid in patient_ids:
        # 70%单病，25%两病，5%可能有其他
        rand = random.random()
        if rand < 0.7:
            patient_diseases[pid] = [random.choice(disease_types)]
        elif rand < 0.95:
            patient_diseases[pid] = disease_types
        else:
            patient_diseases[pid] = [random.choice(disease_types)]
    
    # 生成随访记录
    records = []
    end_date = datetime(2026, 4, 18)
    start_date = end_date - timedelta(days=365)
    
    for _ in range(n_records):
        # 随机选择患者
        pid = random.choice(patient_ids)
        diseases = patient_diseases[pid]
        
        # 为该记录选择一种疾病（如果患者有多种疾病）
        disease = random.choice(diseases)
        
        # 生成随访日期（近12个月）
        days_ago = random.randint(0, 365)
        visit_date = end_date - timedelta(days=days_ago)
        
        # 生成年龄（35-85岁）
        age = random.randint(35, 85)
        
        # 生成性别
        gender = random.choice(['男', '女'])
        
        # 生成血压或血糖数据
        if disease == '高血压':
            # 模拟血压数据（加入一些异常值）
            if random.random() < 0.05:  # 5%异常值
                systolic = random.choice([random.randint(50, 79), random.randint(201, 250)])
                diastolic = random.choice([random.randint(30, 49), random.randint(121, 160)])
            else:
                # 正常范围带一些波动
                systolic = np.random.normal(135, 20)
                diastolic = np.random.normal(85, 12)
                systolic = max(80, min(200, int(systolic)))
                diastolic = max(50, min(120, int(diastolic)))
            fasting_glucose = np.nan
        else:  # 糖尿病
            systolic = np.nan
            diastolic = np.nan
            # 模拟血糖数据（加入一些异常值）
            if random.random() < 0.05:  # 5%异常值
                fasting_glucose = random.choice([random.uniform(0.5, 1.9), random.uniform(20.1, 30)])
            else:
                # 正常范围带一些波动
                fasting_glucose = np.random.normal(7.5, 2.5)
                fasting_glucose = max(2, min(20, fasting_glucose))
        
        # 生成用药情况
        medication = random.choice(['规律', '不规律'])
        
        # 生成随访结论
        if disease == '高血压':
            if systolic < 140 and diastolic < 90:
                conclusion = '控制良好'
            elif systolic < 160 and diastolic < 100:
                conclusion = '控制一般'
            else:
                conclusion = '控制不佳'
        else:  # 糖尿病
            if fasting_glucose < 7.0:
                conclusion = '控制良好'
            elif fasting_glucose < 10.0:
                conclusion = '控制一般'
            else:
                conclusion = '控制不佳'
        
        # 随机添加一些缺失值（约2%）
        if random.random() < 0.02:
            if random.random() < 0.5:
                medication = np.nan
            else:
                conclusion = np.nan
        
        records.append({
            '患者ID': pid,
            '疾病类型': disease,
            '年龄': age,
            '性别': gender,
            '随访日期': visit_date,
            '收缩压': systolic,
            '舒张压': diastolic,
            '空腹血糖': fasting_glucose,
            '用药情况': medication,
            '随访结论': conclusion
        })
    
    df = pd.DataFrame(records)
    
    # 添加一些重复记录（约1%）
    n_duplicates = int(len(df) * 0.01)
    duplicate_indices = random.sample(range(len(df)), n_duplicates)
    duplicates = df.iloc[duplicate_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    
    print(f"数据生成完成！共生成 {len(df)} 条记录")
    return df


# ==================== 2. 数据清洗模块 ====================

def clean_data(df):
    """
    清洗随访数据
    
    参数:
        df: 原始数据框
    
    返回:
        DataFrame: 清洗后的数据框
    """
    print("\n开始数据清洗...")
    print(f"清洗前记录数: {len(df)}")
    
    # 1. 删除重复记录
    df_clean = df.drop_duplicates()
    print(f"删除重复记录后: {len(df_clean)} 条")
    
    # 2. 处理缺失值
    # 删除关键字段缺失的记录
    df_clean = df_clean.dropna(subset=['患者ID', '疾病类型', '随访日期'])
    
    # 用药情况缺失的填充为"不规律"（保守估计）
    df_clean['用药情况'] = df_clean['用药情况'].fillna('不规律')
    
    # 随访结论缺失的根据指标重新计算
    for idx in df_clean[df_clean['随访结论'].isna()].index:
        disease = df_clean.loc[idx, '疾病类型']
        if disease == '高血压':
            sbp = df_clean.loc[idx, '收缩压']
            dbp = df_clean.loc[idx, '舒张压']
            if pd.notna(sbp) and pd.notna(dbp):
                if sbp < 140 and dbp < 90:
                    df_clean.loc[idx, '随访结论'] = '控制良好'
                elif sbp < 160 and dbp < 100:
                    df_clean.loc[idx, '随访结论'] = '控制一般'
                else:
                    df_clean.loc[idx, '随访结论'] = '控制不佳'
        else:  # 糖尿病
            fbg = df_clean.loc[idx, '空腹血糖']
            if pd.notna(fbg):
                if fbg < 7.0:
                    df_clean.loc[idx, '随访结论'] = '控制良好'
                elif fbg < 10.0:
                    df_clean.loc[idx, '随访结论'] = '控制一般'
                else:
                    df_clean.loc[idx, '随访结论'] = '控制不佳'
    
    # 3. 处理异常值
    # 高血压异常值处理
    hypertension_mask = df_clean['疾病类型'] == '高血压'
    
    # 收缩压异常值标记
    sbp_invalid = (df_clean['收缩压'] > 200) | (df_clean['收缩压'] < 80)
    # 舒张压异常值标记
    dbp_invalid = (df_clean['舒张压'] > 120) | (df_clean['舒张压'] < 50)
    
    # 删除严重异常的高血压记录
    invalid_hypertension = hypertension_mask & (sbp_invalid | dbp_invalid)
    df_clean = df_clean[~invalid_hypertension]
    
    # 糖尿病异常值处理
    diabetes_mask = df_clean['疾病类型'] == '糖尿病'
    fbg_invalid = (df_clean['空腹血糖'] > 20) | (df_clean['空腹血糖'] < 2)
    invalid_diabetes = diabetes_mask & fbg_invalid
    df_clean = df_clean[~invalid_diabetes]
    
    print(f"清洗后记录数: {len(df_clean)}")
    print("数据清洗完成！")
    
    return df_clean.reset_index(drop=True)


# ==================== 3. 统计分析模块 ====================

def calculate_statistics(df):
    """
    计算各项统计指标
    
    参数:
        df: 清洗后的数据框
    
    返回:
        dict: 包含各项统计结果的字典
    """
    print("\n开始统计分析...")
    
    stats = {}
    
    # 1. 基础统计
    stats['总记录数'] = len(df)
    stats['高血压患者数'] = len(df[df['疾病类型'] == '高血压'])
    stats['糖尿病患者数'] = len(df[df['疾病类型'] == '糖尿病'])
    stats['唯一患者数'] = df['患者ID'].nunique()
    
    # 2. 随访率统计（假设每位患者每年应随访4次）
    patient_visit_counts = df.groupby('患者ID').size()
    expected_visits = 4
    actual_visits = (patient_visit_counts >= expected_visits).sum()
    stats['随访率'] = actual_visits / len(patient_visit_counts) * 100
    
    # 3. 按疾病类型的控制率
    for disease in ['高血压', '糖尿病']:
        disease_df = df[df['疾病类型'] == disease]
        controlled = len(disease_df[disease_df['随访结论'] == '控制良好'])
        total = len(disease_df)
        stats[f'{disease}控制率'] = controlled / total * 100 if total > 0 else 0
    
    # 4. 用药依从性统计
    medication_stats = df.groupby('疾病类型')['用药情况'].value_counts(normalize=True) * 100
    stats['用药依从性'] = medication_stats.to_dict()
    
    # 5. 用药依从性对控制率的影响
    adherence_impact = df.groupby(['疾病类型', '用药情况', '随访结论']).size().unstack(fill_value=0)
    adherence_rates = df.groupby(['疾病类型', '用药情况'])['随访结论'].apply(
        lambda x: (x == '控制良好').sum() / len(x) * 100
    )
    stats['用药依从性对控制率的影响'] = adherence_rates.to_dict()
    
    # 6. 不同年龄段的控制率分布
    df['年龄段'] = pd.cut(df['年龄'], bins=[34, 45, 55, 65, 75, 85], 
                        labels=['35-45岁', '46-55岁', '56-65岁', '66-75岁', '76-85岁'])
    age_control_rates = df.groupby(['疾病类型', '年龄段'])['随访结论'].apply(
        lambda x: (x == '控制良好').sum() / len(x) * 100
    )
    stats['年龄段控制率'] = age_control_rates.to_dict()
    
    # 7. 月度随访量趋势
    df['月份'] = df['随访日期'].dt.to_period('M')
    monthly_visits = df.groupby(['月份', '疾病类型']).size().unstack(fill_value=0)
    stats['月度随访量'] = monthly_visits
    
    # 8. 月度控制率趋势
    monthly_control = df.groupby(['月份', '疾病类型'])['随访结论'].apply(
        lambda x: (x == '控制良好').sum() / len(x) * 100
    ).unstack(fill_value=0)
    stats['月度控制率'] = monthly_control
    
    print("统计分析完成！")
    return stats


def print_statistics(stats):
    """
    打印统计结果
    
    参数:
        stats: 统计结果字典
    """
    print("\n" + "="*60)
    print("社区医院慢性病随访数据统计报告")
    print("="*60)
    
    print(f"\n【基础统计】")
    print(f"总随访记录数: {stats['总记录数']:,} 条")
    print(f"高血压患者记录: {stats['高血压患者数']:,} 条")
    print(f"糖尿病患者记录: {stats['糖尿病患者数']:,} 条")
    print(f"唯一患者数: {stats['唯一患者数']:,} 人")
    print(f"年度随访率: {stats['随访率']:.2f}%")
    
    print(f"\n【控制率统计】")
    print(f"高血压控制率: {stats['高血压控制率']:.2f}%")
    print(f"糖尿病控制率: {stats['糖尿病控制率']:.2f}%")
    
    print(f"\n【用药依从性】")
    for key, value in stats['用药依从性'].items():
        print(f"  {key[0]} - {key[1]}用药: {value:.2f}%")
    
    print(f"\n【用药依从性对控制率的影响】")
    for key, value in stats['用药依从性对控制率的影响'].items():
        print(f"  {key[0]} - {key[1]}用药控制率: {value:.2f}%")
    
    print(f"\n【年龄段控制率分布】")
    for key, value in stats['年龄段控制率'].items():
        print(f"  {key[0]} - {key[1]}: {value:.2f}%")
    
    print("="*60)


# ==================== 4. 可视化模块 ====================

def create_visualizations(df, stats):
    """
    创建可视化图表
    
    参数:
        df: 清洗后的数据框
        stats: 统计结果字典
    """
    print("\n开始生成可视化图表...")
    
    # 设置图表样式
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. 近12个月不同疾病类型的控制率趋势（折线图）
    fig1, ax1 = plt.subplots(figsize=(12, 6), dpi=300)
    
    monthly_control = stats['月度控制率']
    months = [str(m) for m in monthly_control.index]
    
    if '高血压' in monthly_control.columns:
        ax1.plot(months, monthly_control['高血压'], marker='o', linewidth=2, 
                label='高血压', color='#e74c3c')
    if '糖尿病' in monthly_control.columns:
        ax1.plot(months, monthly_control['糖尿病'], marker='s', linewidth=2, 
                label='糖尿病', color='#3498db')
    
    ax1.set_xlabel('月份', fontsize=12)
    ax1.set_ylabel('控制率 (%)', fontsize=12)
    ax1.set_title('近12个月不同疾病类型的控制率趋势', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('control_rate_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图表1已保存: control_rate_trend.png")
    
    # 2. 不同疾病类型×不同用药依从性的控制率对比（分组柱状图）
    fig2, ax2 = plt.subplots(figsize=(10, 6), dpi=300)
    
    adherence_data = stats['用药依从性对控制率的影响']
    diseases = ['高血压', '糖尿病']
    medications = ['规律', '不规律']
    
    x = np.arange(len(diseases))
    width = 0.35
    
    regular_rates = [adherence_data.get((d, '规律'), 0) for d in diseases]
    irregular_rates = [adherence_data.get((d, '不规律'), 0) for d in diseases]
    
    bars1 = ax2.bar(x - width/2, regular_rates, width, label='规律用药', color='#2ecc71')
    bars2 = ax2.bar(x + width/2, irregular_rates, width, label='不规律用药', color='#e67e22')
    
    ax2.set_xlabel('疾病类型', fontsize=12)
    ax2.set_ylabel('控制率 (%)', fontsize=12)
    ax2.set_title('不同疾病类型×用药依从性的控制率对比', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(diseases)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('medication_adherence_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图表2已保存: medication_adherence_comparison.png")
    
    # 3. 高血压患者的收缩压分布（直方图）
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    
    hypertension_df = df[df['疾病类型'] == '高血压']
    
    # 收缩压分布
    ax3a.hist(hypertension_df['收缩压'].dropna(), bins=30, color='#e74c3c', 
             alpha=0.7, edgecolor='black')
    ax3a.axvline(x=140, color='green', linestyle='--', linewidth=2, label='控制目标(140)')
    ax3a.set_xlabel('收缩压 (mmHg)', fontsize=11)
    ax3a.set_ylabel('频次', fontsize=11)
    ax3a.set_title('高血压患者收缩压分布', fontsize=13, fontweight='bold')
    ax3a.legend(fontsize=9)
    ax3a.grid(True, alpha=0.3)
    
    # 舒张压分布
    ax3b.hist(hypertension_df['舒张压'].dropna(), bins=30, color='#9b59b6', 
             alpha=0.7, edgecolor='black')
    ax3b.axvline(x=90, color='green', linestyle='--', linewidth=2, label='控制目标(90)')
    ax3b.set_xlabel('舒张压 (mmHg)', fontsize=11)
    ax3b.set_ylabel('频次', fontsize=11)
    ax3b.set_title('高血压患者舒张压分布', fontsize=13, fontweight='bold')
    ax3b.legend(fontsize=9)
    ax3b.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('blood_pressure_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图表3已保存: blood_pressure_distribution.png")
    
    # 4. 糖尿病患者的空腹血糖分布（直方图）
    fig4, ax4 = plt.subplots(figsize=(10, 6), dpi=300)
    
    diabetes_df = df[df['疾病类型'] == '糖尿病']
    
    ax4.hist(diabetes_df['空腹血糖'].dropna(), bins=30, color='#3498db', 
            alpha=0.7, edgecolor='black')
    ax4.axvline(x=7.0, color='green', linestyle='--', linewidth=2, label='控制目标(7.0)')
    ax4.set_xlabel('空腹血糖 (mmol/L)', fontsize=12)
    ax4.set_ylabel('频次', fontsize=12)
    ax4.set_title('糖尿病患者空腹血糖分布', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('glucose_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图表4已保存: glucose_distribution.png")
    
    # 5. 不同疾病类型的患者占比（饼图）
    fig5, ax5 = plt.subplots(figsize=(8, 8), dpi=300)
    
    disease_counts = df['疾病类型'].value_counts()
    colors = ['#e74c3c', '#3498db']
    explode = (0.05, 0.05)
    
    wedges, texts, autotexts = ax5.pie(disease_counts, labels=disease_counts.index,
                                        autopct='%1.1f%%', startangle=90,
                                        colors=colors, explode=explode,
                                        shadow=True, textprops={'fontsize': 11})
    
    # 添加数量标签
    for i, (wedge, count) in enumerate(zip(wedges, disease_counts)):
        ang = (wedge.theta2 - wedge.theta1)/2. + wedge.theta1
        y = np.sin(np.deg2rad(ang))
        x = np.cos(np.deg2rad(ang))
        ax5.annotate(f'\n{count:,}人', xy=(x*0.7, y*0.7), fontsize=10, ha='center')
    
    ax5.set_title('不同疾病类型的患者占比', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('disease_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图表5已保存: disease_distribution.png")
    
    # 6. 月度随访量趋势（额外图表）
    fig6, ax6 = plt.subplots(figsize=(12, 6), dpi=300)
    
    monthly_visits = stats['月度随访量']
    months = [str(m) for m in monthly_visits.index]
    
    if '高血压' in monthly_visits.columns:
        ax6.plot(months, monthly_visits['高血压'], marker='o', linewidth=2, 
                label='高血压', color='#e74c3c')
    if '糖尿病' in monthly_visits.columns:
        ax6.plot(months, monthly_visits['糖尿病'], marker='s', linewidth=2, 
                label='糖尿病', color='#3498db')
    
    ax6.set_xlabel('月份', fontsize=12)
    ax6.set_ylabel('随访量', fontsize=12)
    ax6.set_title('近12个月随访量趋势', fontsize=14, fontweight='bold')
    ax6.legend(fontsize=10)
    ax6.tick_params(axis='x', rotation=45)
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('monthly_visit_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图表6已保存: monthly_visit_trend.png")
    
    print("所有图表生成完成！")


# ==================== 5. 主程序入口 ====================

def main():
    """
    主程序入口
    """
    print("="*60)
    print("社区医院慢性病随访数据分析系统")
    print("="*60)
    
    # 设置随机种子以保证结果可复现
    np.random.seed(42)
    random.seed(42)
    
    # 1. 生成数据
    raw_data = generate_patient_data(n_patients=5000, n_records=60000)
    
    # 2. 数据清洗
    clean_df = clean_data(raw_data)
    
    # 3. 统计分析
    statistics = calculate_statistics(clean_df)
    
    # 4. 打印统计结果
    print_statistics(statistics)
    
    # 5. 生成可视化图表
    create_visualizations(clean_df, statistics)
    
    # 6. 保存清洗后的数据
    clean_df.to_csv('cleaned_followup_data.csv', index=False, encoding='utf-8-sig')
    print("\n清洗后的数据已保存: cleaned_followup_data.csv")
    
    print("\n" + "="*60)
    print("分析完成！所有结果已保存。")
    print("="*60)


if __name__ == '__main__':
    main()

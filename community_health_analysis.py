# -*- coding: utf-8 -*-
"""
社区医院慢性病随访数据分析系统
功能：模拟高血压、糖尿病患者随访数据，进行统计分析和可视化
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi']
plt.rcParams['axes.unicode_minus'] = False


def generate_followup_data(n_records=60000, seed=42):
    """
    生成模拟随访数据
    
    参数:
        n_records: 记录数量
        seed: 随机种子
    
    返回:
        DataFrame: 随访数据
    """
    np.random.seed(seed)
    random.seed(seed)
    
    n_patients = 5000
    patient_ids = [f'P{str(i).zfill(5)}' for i in range(1, n_patients + 1)]
    
    disease_types = ['高血压', '糖尿病']
    disease_weights = [0.6, 0.4]
    
    genders = ['男', '女']
    
    start_date = datetime(2024, 4, 1)
    end_date = datetime(2025, 3, 31)
    
    medication_status = ['规律', '不规律']
    medication_weights = [0.7, 0.3]
    
    data = []
    
    for _ in range(n_records):
        patient_id = random.choice(patient_ids)
        disease_type = np.random.choice(disease_types, p=disease_weights)
        age = np.random.randint(35, 86)
        gender = np.random.choice(genders)
        
        days_range = (end_date - start_date).days
        random_days = random.randint(0, days_range)
        followup_date = start_date + timedelta(days=random_days)
        
        medication = np.random.choice(medication_status, p=medication_weights)
        
        if disease_type == '高血压':
            base_sbp = 130 if medication == '规律' else 145
            base_dbp = 82 if medication == '规律' else 90
            sbp = int(np.random.normal(base_sbp, 15))
            dbp = int(np.random.normal(base_dbp, 10))
            sbp = max(80, min(200, sbp))
            dbp = max(50, min(130, dbp))
            fbg = np.nan
            
            if sbp < 140 and dbp < 90:
                conclusion = '控制良好'
            elif sbp < 160 and dbp < 100:
                conclusion = '控制一般'
            else:
                conclusion = '控制不佳'
        else:
            base_fbg = 6.5 if medication == '规律' else 8.0
            fbg = round(np.random.normal(base_fbg, 1.5), 1)
            fbg = max(2.0, min(20.0, fbg))
            sbp = np.nan
            dbp = np.nan
            
            if fbg < 7.0:
                conclusion = '控制良好'
            elif fbg < 9.0:
                conclusion = '控制一般'
            else:
                conclusion = '控制不佳'
        
        if random.random() < 0.02:
            if disease_type == '高血压':
                if random.random() < 0.5:
                    sbp = np.nan
                else:
                    dbp = np.nan
            else:
                fbg = np.nan
        
        if random.random() < 0.01:
            if disease_type == '高血压':
                sbp = random.choice([75, 210, 220])
            else:
                fbg = random.choice([1.5, 22.0, 25.0])
        
        data.append({
            '患者ID': patient_id,
            '疾病类型': disease_type,
            '年龄': age,
            '性别': gender,
            '随访日期': followup_date,
            '收缩压': sbp,
            '舒张压': dbp,
            '空腹血糖': fbg,
            '用药情况': medication,
            '随访结论': conclusion
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values('随访日期').reset_index(drop=True)
    
    return df


def clean_data(df):
    """
    数据清洗：处理缺失值、异常值、重复记录
    
    参数:
        df: 原始数据DataFrame
    
    返回:
        DataFrame: 清洗后的数据
    """
    print("=" * 50)
    print("数据清洗报告")
    print("=" * 50)
    
    original_count = len(df)
    print(f"原始记录数: {original_count}")
    
    duplicate_count = df.duplicated().sum()
    print(f"发现重复记录: {duplicate_count} 条")
    df = df.drop_duplicates()
    
    missing_before = df.isnull().sum().sum()
    print(f"清洗前缺失值总数: {missing_before}")
    
    hypertension_mask = df['疾病类型'] == '高血压'
    diabetes_mask = df['疾病类型'] == '糖尿病'
    
    sbp_invalid = hypertension_mask & ((df['收缩压'] > 200) | (df['收缩压'] < 80))
    dbp_invalid = hypertension_mask & ((df['舒张压'] > 130) | (df['舒张压'] < 50))
    fbg_invalid = diabetes_mask & ((df['空腹血糖'] > 20) | (df['空腹血糖'] < 2))
    
    invalid_count = sbp_invalid.sum() + dbp_invalid.sum() + fbg_invalid.sum()
    print(f"发现异常值记录: {invalid_count} 条")
    
    df.loc[sbp_invalid, '收缩压'] = np.nan
    df.loc[dbp_invalid, '舒张压'] = np.nan
    df.loc[fbg_invalid, '空腹血糖'] = np.nan
    
    hypertension_valid = hypertension_mask & df['收缩压'].notna() & df['舒张压'].notna()
    df.loc[hypertension_valid, '随访结论'] = df.loc[hypertension_valid].apply(
        lambda row: '控制良好' if row['收缩压'] < 140 and row['舒张压'] < 90 else
                   ('控制一般' if row['收缩压'] < 160 and row['舒张压'] < 100 else '控制不佳'),
        axis=1
    )
    
    diabetes_valid = diabetes_mask & df['空腹血糖'].notna()
    df.loc[diabetes_valid, '随访结论'] = df.loc[diabetes_valid, '空腹血糖'].apply(
        lambda x: '控制良好' if x < 7.0 else ('控制一般' if x < 9.0 else '控制不佳')
    )
    
    df_clean = df.dropna(subset=['收缩压', '舒张压', '空腹血糖'], how='all')
    
    final_count = len(df_clean)
    print(f"清洗后记录数: {final_count}")
    print(f"共删除记录: {original_count - final_count} 条")
    print("=" * 50)
    
    return df_clean


def calculate_statistics(df):
    """
    统计分析
    
    参数:
        df: 清洗后的数据
    
    返回:
        dict: 统计结果字典
    """
    print("\n" + "=" * 50)
    print("统计分析报告")
    print("=" * 50)
    
    stats = {}
    
    total_patients = df['患者ID'].nunique()
    total_followups = len(df)
    stats['总患者数'] = total_patients
    stats['总随访次数'] = total_followups
    stats['平均随访次数'] = round(total_followups / total_patients, 2)
    
    print(f"\n总患者数: {total_patients}")
    print(f"总随访次数: {total_followups}")
    print(f"平均随访次数: {stats['平均随访次数']}")
    
    print("\n--- 不同疾病类型统计 ---")
    disease_stats = df.groupby('疾病类型').agg({
        '患者ID': 'nunique',
        '随访日期': 'count'
    }).rename(columns={'患者ID': '患者数', '随访日期': '随访次数'})
    
    disease_stats['随访率'] = (disease_stats['随访次数'] / disease_stats['患者数'] / 12 * 100).round(2)
    stats['疾病统计'] = disease_stats
    print(disease_stats)
    
    print("\n--- 控制率统计 ---")
    control_stats = df.groupby(['疾病类型', '随访结论']).size().unstack(fill_value=0)
    control_rate = (control_stats['控制良好'] / control_stats.sum(axis=1) * 100).round(2)
    control_stats['控制良好率(%)'] = control_rate
    stats['控制率统计'] = control_stats
    print(control_stats)
    
    print("\n--- 用药依从性统计 ---")
    medication_stats = df.groupby(['疾病类型', '用药情况']).agg({
        '随访结论': lambda x: (x == '控制良好').sum() / len(x) * 100
    }).round(2).rename(columns={'随访结论': '控制良好率(%)'})
    stats['用药依从性统计'] = medication_stats
    print(medication_stats)
    
    print("\n--- 年龄分布统计 ---")
    age_bins = [0, 45, 55, 65, 75, 100]
    age_labels = ['<45岁', '45-54岁', '55-64岁', '65-74岁', '≥75岁']
    df['年龄段'] = pd.cut(df['年龄'], bins=age_bins, labels=age_labels)
    
    age_control = df.groupby(['疾病类型', '年龄段']).apply(
        lambda x: (x['随访结论'] == '控制良好').sum() / len(x) * 100
    ).round(2).unstack()
    stats['年龄段控制率'] = age_control
    print(age_control)
    
    print("\n--- 月度随访量趋势 ---")
    df['月份'] = df['随访日期'].dt.to_period('M')
    monthly_followup = df.groupby(['月份', '疾病类型']).size().unstack(fill_value=0)
    stats['月度随访量'] = monthly_followup
    print(monthly_followup)
    
    print("\n--- 月度控制率趋势 ---")
    monthly_control = df.groupby(['月份', '疾病类型']).apply(
        lambda x: (x['随访结论'] == '控制良好').sum() / len(x) * 100
    ).round(2).unstack()
    stats['月度控制率'] = monthly_control
    print(monthly_control)
    
    print("=" * 50)
    
    return stats


def create_visualizations(df, stats, output_dir='.'):
    """
    创建可视化图表
    
    参数:
        df: 数据DataFrame
        stats: 统计结果字典
        output_dir: 输出目录
    """
    print("\n" + "=" * 50)
    print("生成可视化图表")
    print("=" * 50)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    ax1 = axes[0, 0]
    monthly_control = stats['月度控制率']
    months = [str(m) for m in monthly_control.index]
    
    ax1.plot(months, monthly_control['高血压'], marker='o', linewidth=2, 
             label='高血压', color='#E74C3C')
    ax1.plot(months, monthly_control['糖尿病'], marker='s', linewidth=2, 
             label='糖尿病', color='#3498DB')
    
    ax1.set_xlabel('月份', fontsize=12)
    ax1.set_ylabel('控制良好率(%)', fontsize=12)
    ax1.set_title('近12个月不同疾病类型控制率趋势', fontsize=14, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    ax2 = axes[0, 1]
    medication_control = df.groupby(['疾病类型', '用药情况']).apply(
        lambda x: (x['随访结论'] == '控制良好').sum() / len(x) * 100
    ).round(2).unstack()
    
    x = np.arange(len(medication_control.index))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, medication_control['规律'], width, 
                    label='规律用药', color='#27AE60')
    bars2 = ax2.bar(x + width/2, medication_control['不规律'], width, 
                    label='不规律用药', color='#E67E22')
    
    ax2.set_xlabel('疾病类型', fontsize=12)
    ax2.set_ylabel('控制良好率(%)', fontsize=12)
    ax2.set_title('不同疾病类型×用药依从性的控制率对比', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(medication_control.index)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)
    
    ax3 = axes[1, 0]
    
    hypertension_data = df[df['疾病类型'] == '高血压']['收缩压'].dropna()
    diabetes_data = df[df['疾病类型'] == '糖尿病']['空腹血糖'].dropna()
    
    ax3.hist(hypertension_data, bins=30, alpha=0.7, label=f'高血压收缩压 (n={len(hypertension_data)})', 
             color='#E74C3C', edgecolor='black')
    ax3.axvline(x=140, color='red', linestyle='--', linewidth=2, label='控制标准线(140mmHg)')
    
    ax3.set_xlabel('收缩压(mmHg)', fontsize=12)
    ax3.set_ylabel('频数', fontsize=12)
    ax3.set_title('高血压患者收缩压分布', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    disease_counts = df.groupby('疾病类型')['患者ID'].nunique()
    colors = ['#E74C3C', '#3498DB']
    explode = (0.05, 0)
    
    wedges, texts, autotexts = ax4.pie(disease_counts, labels=disease_counts.index, 
                                        autopct='%1.1f%%', colors=colors, explode=explode,
                                        shadow=True, startangle=90)
    ax4.set_title('不同疾病类型患者占比', fontsize=14, fontweight='bold')
    
    for autotext in autotexts:
        autotext.set_fontsize(12)
        autotext.set_fontweight('bold')
    
    plt.tight_layout()
    
    output_path = f"{output_dir}/慢性病随访分析图表.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"图表已保存: {output_path}")
    
    fig2, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(diabetes_data, bins=30, alpha=0.7, 
            label=f'糖尿病空腹血糖 (n={len(diabetes_data)})', 
            color='#3498DB', edgecolor='black')
    ax.axvline(x=7.0, color='red', linestyle='--', linewidth=2, label='控制标准线(7.0mmol/L)')
    
    ax.set_xlabel('空腹血糖(mmol/L)', fontsize=12)
    ax.set_ylabel('频数', fontsize=12)
    ax.set_title('糖尿病患者空腹血糖分布', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    output_path2 = f"{output_dir}/糖尿病血糖分布图.png"
    plt.savefig(output_path2, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"图表已保存: {output_path2}")
    
    plt.close('all')
    print("=" * 50)


def generate_report(df, stats, output_dir='.'):
    """
    生成分析报告
    
    参数:
        df: 数据DataFrame
        stats: 统计结果字典
        output_dir: 输出目录
    """
    print("\n" + "=" * 50)
    print("慢性病随访数据分析报告")
    print("=" * 50)
    
    print("\n【一、数据概况】")
    print(f"  • 分析时间范围: 2024年4月 - 2025年3月")
    print(f"  • 总患者数: {stats['总患者数']} 人")
    print(f"  • 总随访次数: {stats['总随访次数']} 次")
    print(f"  • 平均随访次数: {stats['平均随访次数']} 次/人")
    
    print("\n【二、疾病类型分布】")
    disease_dist = df.groupby('疾病类型')['患者ID'].nunique()
    for disease, count in disease_dist.items():
        pct = count / disease_dist.sum() * 100
        print(f"  • {disease}: {count} 人 ({pct:.1f}%)")
    
    print("\n【三、控制率分析】")
    control_stats = stats['控制率统计']
    for disease in control_stats.index:
        good_rate = control_stats.loc[disease, '控制良好率(%)']
        print(f"  • {disease}控制良好率: {good_rate}%")
    
    print("\n【四、用药依从性影响】")
    med_stats = stats['用药依从性统计']
    for disease in med_stats.index.get_level_values(0).unique():
        regular_rate = med_stats.loc[(disease, '规律'), '控制良好率(%)']
        irregular_rate = med_stats.loc[(disease, '不规律'), '控制良好率(%)']
        improvement = regular_rate - irregular_rate
        print(f"  • {disease}: 规律用药控制率({regular_rate}%) vs 不规律用药({irregular_rate}%)")
        print(f"    规律用药可提高控制率 {improvement:.1f} 个百分点")
    
    print("\n【五、年龄段控制率分布】")
    age_control = stats['年龄段控制率']
    print(age_control.to_string())
    
    print("\n【六、管理建议】")
    print("  1. 加强用药依从性教育，规律用药可显著提高控制率")
    print("  2. 重点关注65岁以上老年患者的随访管理")
    print("  3. 针对控制不佳患者增加随访频次")
    print("  4. 开展健康宣教，提高患者自我管理意识")
    
    print("\n" + "=" * 50)


def main():
    """
    主函数
    """
    print("\n" + "=" * 60)
    print("  社区医院慢性病随访数据分析系统")
    print("=" * 60)
    
    print("\n[步骤1] 生成模拟数据...")
    df_raw = generate_followup_data(n_records=60000)
    print(f"成功生成 {len(df_raw)} 条随访记录")
    
    print("\n[步骤2] 数据清洗...")
    df_clean = clean_data(df_raw)
    
    print("\n[步骤3] 统计分析...")
    stats = calculate_statistics(df_clean)
    
    print("\n[步骤4] 生成可视化图表...")
    create_visualizations(df_clean, stats)
    
    print("\n[步骤5] 生成分析报告...")
    generate_report(df_clean, stats)
    
    df_clean.to_csv('随访数据_清洗后.csv', index=False, encoding='utf-8-sig')
    print("\n清洗后数据已保存: 随访数据_清洗后.csv")
    
    print("\n" + "=" * 60)
    print("  分析完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()

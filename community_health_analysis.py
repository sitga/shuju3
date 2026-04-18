# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
random.seed(42)


def generate_data(n_records=60000):
    print("=" * 60)
    print("开始生成模拟数据...")
    print("=" * 60)

    disease_types = ['高血压', '糖尿病']
    genders = ['男', '女']
    medication_status = ['规律', '不规律']

    data = []

    start_date = datetime.now() - timedelta(days=365)

    for i in range(n_records):
        patient_id = f'P{str(i % 10000).zfill(5)}'
        disease = np.random.choice(disease_types, p=[0.6, 0.4])
        age = int(np.random.normal(65, 12))
        age = max(35, min(95, age))
        gender = np.random.choice(genders, p=[0.52, 0.48])

        days_offset = np.random.randint(0, 365)
        follow_up_date = start_date + timedelta(days=days_offset)

        medication = np.random.choice(medication_status, p=[0.7, 0.3])

        sbp, dbp, fbg = np.nan, np.nan, np.nan

        if disease == '高血压':
            if medication == '规律':
                sbp = np.random.normal(135, 15)
                dbp = np.random.normal(85, 10)
            else:
                sbp = np.random.normal(150, 20)
                dbp = np.random.normal(95, 12)
            sbp = max(70, min(220, sbp))
            dbp = max(50, min(130, dbp))

            if sbp < 140 and dbp < 90:
                conclusion = '控制良好'
            elif sbp < 160 and dbp < 100:
                conclusion = '控制一般'
            else:
                conclusion = '控制不佳'
        else:
            if medication == '规律':
                fbg = np.random.normal(6.8, 1.5)
            else:
                fbg = np.random.normal(9.5, 2.5)
            fbg = max(1.5, min(25, fbg))

            if fbg < 7.0:
                conclusion = '控制良好'
            elif fbg < 10.0:
                conclusion = '控制一般'
            else:
                conclusion = '控制不佳'

        if np.random.random() < 0.02:
            sbp = np.nan if disease == '高血压' else sbp
            dbp = np.nan if disease == '高血压' else dbp
            fbg = np.nan if disease == '糖尿病' else fbg

        data.append({
            '患者ID': patient_id,
            '疾病类型': disease,
            '年龄': age,
            '性别': gender,
            '随访日期': follow_up_date,
            '收缩压': round(sbp, 1) if not np.isnan(sbp) else np.nan,
            '舒张压': round(dbp, 1) if not np.isnan(dbp) else np.nan,
            '空腹血糖': round(fbg, 1) if not np.isnan(fbg) else np.nan,
            '用药情况': medication,
            '随访结论': conclusion
        })

    df = pd.DataFrame(data)

    for _ in range(500):
        idx = np.random.randint(0, len(df))
        df = pd.concat([df, df.iloc[[idx]]], ignore_index=True)

    print(f"数据生成完成，共 {len(df)} 条记录")
    return df


def clean_data(df):
    print("\n" + "=" * 60)
    print("开始数据清洗...")
    print("=" * 60)

    print(f"\n原始数据量: {len(df)} 条")

    duplicates = df.duplicated().sum()
    print(f"重复记录数: {duplicates} 条")
    df = df.drop_duplicates().copy()
    print(f"删除重复后数据量: {len(df)} 条")

    missing_before = df.isnull().sum().sum()
    print(f"\n缺失值总数: {missing_before} 个")

    hypertension_mask = df['疾病类型'] == '高血压'
    diabetes_mask = df['疾病类型'] == '糖尿病'

    for col in ['收缩压', '舒张压']:
        median_val = df.loc[hypertension_mask, col].median()
        df.loc[hypertension_mask, col] = df.loc[hypertension_mask, col].fillna(median_val)

    median_fbg = df.loc[diabetes_mask, '空腹血糖'].median()
    df.loc[diabetes_mask, '空腹血糖'] = df.loc[diabetes_mask, '空腹血糖'].fillna(median_fbg)

    missing_after = df.isnull().sum().sum()
    print(f"填充缺失值后剩余缺失数: {missing_after} 个")

    print("\n处理异常值...")
    hypertension_mask = df['疾病类型'] == '高血压'
    diabetes_mask = df['疾病类型'] == '糖尿病'

    sbp_outliers = ((df['收缩压'] > 200) | (df['收缩压'] < 80)) & hypertension_mask
    dbp_outliers = ((df['舒张压'] > 120) | (df['舒张压'] < 50)) & hypertension_mask
    fbg_outliers = ((df['空腹血糖'] > 20) | (df['空腹血糖'] < 2)) & diabetes_mask

    print(f"收缩压异常值: {sbp_outliers.sum()} 条")
    print(f"舒张压异常值: {dbp_outliers.sum()} 条")
    print(f"空腹血糖异常值: {fbg_outliers.sum()} 条")

    df.loc[sbp_outliers, '收缩压'] = df.loc[hypertension_mask, '收缩压'].median()
    df.loc[dbp_outliers, '舒张压'] = df.loc[hypertension_mask, '舒张压'].median()
    df.loc[fbg_outliers, '空腹血糖'] = df.loc[diabetes_mask, '空腹血糖'].median()

    print(f"\n清洗后数据量: {len(df)} 条")
    return df


def statistical_analysis(df):
    print("\n" + "=" * 60)
    print("开始统计分析...")
    print("=" * 60)

    print("\n【1. 基本统计信息】")
    print(f"总随访记录数: {len(df)} 条")
    print(f"患者总数: {df['患者ID'].nunique()} 人")
    print(f"平均年龄: {df['年龄'].mean():.1f} 岁")

    print("\n【2. 疾病类型分布】")
    disease_dist = df['疾病类型'].value_counts()
    disease_dist_pct = df['疾病类型'].value_counts(normalize=True) * 100
    for disease in disease_dist.index:
        print(f"{disease}: {disease_dist[disease]} 条 ({disease_dist_pct[disease]:.1f}%)")

    print("\n【3. 用药依从性分析】")
    medication_stats = df.groupby('疾病类型')['用药情况'].value_counts(normalize=True).unstack() * 100
    print(medication_stats.round(1))

    print("\n【4. 控制率分析】")
    df['是否控制良好'] = ((df['疾病类型'] == '高血压') & (df['收缩压'] < 140) & (df['舒张压'] < 90)) | \
                         ((df['疾病类型'] == '糖尿病') & (df['空腹血糖'] < 7.0))

    control_rate = df.groupby('疾病类型')['是否控制良好'].agg(['count', 'mean'])
    control_rate['mean'] = control_rate['mean'] * 100
    control_rate.columns = ['随访数', '控制率(%)']
    print(control_rate.round(1))

    print("\n【5. 用药依从性对控制率的影响】")
    medication_control = df.groupby(['疾病类型', '用药情况'])['是否控制良好'].mean().unstack() * 100
    print(medication_control.round(1))

    print("\n【6. 年龄段控制率分布】")
    bins = [35, 45, 55, 65, 75, 100]
    labels = ['35-44岁', '45-54岁', '55-64岁', '65-74岁', '75岁以上']
    df['年龄段'] = pd.cut(df['年龄'], bins=bins, labels=labels, right=False)

    age_control = df.groupby(['疾病类型', '年龄段'], observed=True)['是否控制良好'].mean().unstack() * 100
    print(age_control.round(1))

    print("\n【7. 月度随访量趋势】")
    df['随访月份'] = df['随访日期'].dt.to_period('M')
    monthly_stats = df.groupby(['随访月份', '疾病类型']).size().unstack(fill_value=0)
    print(monthly_stats)

    return df, monthly_stats


def create_visualizations(df, monthly_stats):
    print("\n" + "=" * 60)
    print("开始生成可视化图表...")
    print("=" * 60)

    plt.rcParams['figure.dpi'] = 300

    print("\n生成图表1: 近12个月不同疾病类型的控制率趋势（折线图）...")
    monthly_control = df.groupby(['随访月份', '疾病类型'])['是否控制良好'].mean().unstack() * 100

    fig, ax = plt.subplots(figsize=(12, 6))
    monthly_control.plot(kind='line', marker='o', linewidth=2, ax=ax)
    ax.set_title('近12个月不同疾病类型的控制率趋势', fontsize=14, pad=20)
    ax.set_xlabel('随访月份', fontsize=12)
    ax.set_ylabel('控制率 (%)', fontsize=12)
    ax.legend(title='疾病类型')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('monthly_control_rate_trend.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("生成图表2: 不同疾病类型×用药依从性的控制率对比（分组柱状图）...")
    medication_control = df.groupby(['疾病类型', '用药情况'])['是否控制良好'].mean().unstack() * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(medication_control.index))
    width = 0.35

    ax.bar(x - width / 2, medication_control['规律'], width, label='规律用药', color='#2E8B57')
    ax.bar(x + width / 2, medication_control['不规律'], width, label='不规律用药', color='#CD5C5C')

    ax.set_xlabel('疾病类型', fontsize=12)
    ax.set_ylabel('控制率 (%)', fontsize=12)
    ax.set_title('不同疾病类型与用药依从性的控制率对比', fontsize=14, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(medication_control.index)
    ax.legend()

    for i in range(len(medication_control.index)):
        ax.text(i - width / 2, medication_control['规律'].iloc[i] + 1,
                f'{medication_control["规律"].iloc[i]:.1f}%', ha='center', fontsize=10)
        ax.text(i + width / 2, medication_control['不规律'].iloc[i] + 1,
                f'{medication_control["不规律"].iloc[i]:.1f}%', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig('medication_control_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("生成图表3: 高血压患者的收缩压分布（直方图）...")
    hypertension_data = df[df['疾病类型'] == '高血压']['收缩压']

    fig, ax = plt.subplots(figsize=(10, 6))
    n, bins, patches = ax.hist(hypertension_data, bins=30, edgecolor='black', alpha=0.7, color='#4682B4')
    ax.axvline(x=140, color='red', linestyle='--', linewidth=2, label='控制阈值 (140mmHg)')
    ax.set_title('高血压患者的收缩压分布', fontsize=14, pad=20)
    ax.set_xlabel('收缩压 (mmHg)', fontsize=12)
    ax.set_ylabel('人数', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('hypertension_sbp_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("生成图表4: 糖尿病患者的空腹血糖分布（直方图）...")
    diabetes_data = df[df['疾病类型'] == '糖尿病']['空腹血糖']

    fig, ax = plt.subplots(figsize=(10, 6))
    n, bins, patches = ax.hist(diabetes_data, bins=30, edgecolor='black', alpha=0.7, color='#FF8C00')
    ax.axvline(x=7.0, color='red', linestyle='--', linewidth=2, label='控制阈值 (7.0mmol/L)')
    ax.set_title('糖尿病患者的空腹血糖分布', fontsize=14, pad=20)
    ax.set_xlabel('空腹血糖 (mmol/L)', fontsize=12)
    ax.set_ylabel('人数', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('diabetes_fbg_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("生成图表5: 不同疾病类型的患者占比（饼图）...")
    disease_counts = df['疾病类型'].value_counts()

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ['#FF6B6B', '#4ECDC4']
    wedges, texts, autotexts = ax.pie(
        disease_counts.values,
        labels=disease_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        textprops={'fontsize': 12}
    )
    ax.set_title('不同疾病类型的患者占比', fontsize=14, pad=20)

    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')

    plt.tight_layout()
    plt.savefig('disease_distribution_pie.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\n所有图表已保存为PNG格式 (300dpi)！")


def main():
    print("社区医院慢性病管理数据分析系统")
    print("=" * 60)

    df = generate_data(60000)

    df = clean_data(df)

    df, monthly_stats = statistical_analysis(df)

    create_visualizations(df, monthly_stats)

    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)
    print("\n输出文件:")
    print("1. monthly_control_rate_trend.png - 月度控制率趋势折线图")
    print("2. medication_control_comparison.png - 用药依从性控制率对比柱状图")
    print("3. hypertension_sbp_distribution.png - 高血压收缩压分布直方图")
    print("4. diabetes_fbg_distribution.png - 糖尿病空腹血糖分布直方图")
    print("5. disease_distribution_pie.png - 疾病类型占比饼图")


if __name__ == '__main__':
    main()

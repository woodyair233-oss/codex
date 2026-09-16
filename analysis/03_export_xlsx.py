# -*- coding: utf-8 -*-
"""Step 3: bundle result tables into one workbook (static analysis output, no formulas)."""
import sys, json, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
OUT = sys.argv[1]; XLSX = sys.argv[2]
s = json.load(open(f'{OUT}/summary.json'))
wb = Workbook(); ws = wb.active; ws.title = '说明'
H = Font(name='Arial', bold=True, color='FFFFFF'); B = Font(name='Arial'); T = Font(name='Arial', bold=True, size=13)
fill = PatternFill('solid', fgColor='2A78D6'); thin = Side(style='thin', color='D9DDE3')
def write_df(ws, df, r0=1, title=None):
    r = r0
    if title:
        ws.cell(r, 1, title).font = T; r += 2
    for j, col in enumerate(df.columns, 1):
        c_ = ws.cell(r, j, str(col)); c_.font = H; c_.fill = fill; c_.alignment = Alignment(wrap_text=True, vertical='center')
    for i, row in enumerate(df.itertuples(index=False), r + 1):
        for j, v in enumerate(row, 1):
            c_ = ws.cell(i, j, None if pd.isna(v) else v); c_.font = B
            c_.border = Border(bottom=thin)
    for j, col in enumerate(df.columns, 1):
        w = max([len(str(col))] + [len(str(v)) for v in df.iloc[:, j - 1].astype(str)]) if len(df) else len(str(col))
        ws.column_dimensions[get_column_letter(j)].width = min(max(10, w * 1.4), 60)
    return r + len(df) + 2
notes = pd.DataFrame({'项目': [
    '数据来源', '分析队列', '主要结局', '次要结局', '分组(功能比较)', '模型', '内部验证', '缺失值处理', '统计软件', '重要数据质量警示', '生成日期'],
    '内容': [
    '结直肠癌术后吻合口瘘内镜诊疗登记表（原始表 121 行，去除重复表头后 120 例）',
    f"有内镜评估且记录瘘口转归者 {s['n_cohort']} 例",
    '瘘口愈合（转归栏含“愈合”且非“未愈合/假性愈合”）',
    '内镜单独成功=愈合且未行二次造口；LARS 分级(良好/一般/差)；性生活评分分级',
    '内镜组=未行二次造口；手术组=二次造口(±内镜)',
    '多变量 logistic 回归（4 个二分类预测因子），候选模型以重复10折交叉验证 AUC 比较后选定',
    'bootstrap 500 次 optimism 校正 AUC、校准斜率；10 折交叉验证 AUC；Hosmer-Lemeshow',
    '建模变量缺失以中位数/众数单一填补（缺失比例见 summary.json）；描述性分析为完整病例',
    'Python 3.11: pandas, scipy, statsmodels, scikit-learn',
    '“性生活评分”列与“lars评分”列在 91 例同时有值者中 90 例完全相同，疑为整列复制，性功能结果不可作为独立证据',
    '2026-09-16']})
write_df(ws, notes, title='吻合口瘘内镜治疗：成功因素分析与功能比较 — 结果工作簿')
sheets = [('表1 基线(按愈合)', 'table1_by_healing.csv', '表1 基线特征与内镜治疗：愈合组 vs 未愈合组'),
          ('表2 单变量logistic', 'table2_univariable_logistic.csv', '表2 单变量 logistic 回归（结局：瘘口愈合）'),
          ('表3 多变量模型', 'table3_multivariable_logistic.csv', '表3 最终多变量模型（模型B，4 变量）'),
          ('表3b 模型D', 'table3d_model_D_logtime.csv', '表3b 备选模型D：时间变量取对数'),
          ('表3c 敏感度', 'table3c_sensitivity_success_without_stoma.csv', '表3c 敏感度分析：结局=愈合且无二次造口'),
          ('表3d LASSO', 'lasso_coefficients.csv', 'LASSO 标准化系数（10折CV选λ）'),
          ('表4 计分表', 'table4_nomogram_points.csv', '表4 列线图计分（每项分值）'),
          ('表4b 总分-概率', 'table4b_points_to_probability.csv', '表4b 总分 → 预测愈合概率'),
          ('表5 功能比较', 'table5_function_by_group.csv', '表5 LARS 与性生活评分：内镜组 vs 手术组'),
          ('表5b 仅愈合者LARS', 'table5b_lars_healed_only.csv', '表5b 仅瘘口愈合者的 LARS 分布'),
          ('表6 校正分析', 'table6_function_adjusted.csv', '表6 多变量 logistic（直肠吻合者）：重度LARS / 性功能差'),
          ('表7 组间次要结局', 'table7_group_secondary.csv', '表7 组间次要结局'),
          ('治疗方式', 'table_modality.csv', '内镜治疗方式与愈合')]
for name, f, title in sheets:
    df = pd.read_csv(f'{OUT}/results/{f}')
    w = wb.create_sheet(name); write_df(w, df, title=title)
w = wb.create_sheet('变量字典')
dic = pd.DataFrame([
    ('healed', '瘘口愈合：转归含“愈合”且非未愈合/假性愈合', '0/1'),
    ('endo_success_no_stoma', '愈合且未行二次造口', '0/1'),
    ('second_stoma', '瘘后二次造口(含外院)；造口方式为还纳者记0', '0/1'),
    ('anast_cm', '吻合口距肛缘距离，取自瘘口描述“距肛缘X cm见吻合口”，缺失时取肿瘤位置文本', 'cm'),
    ('leak_size_cm', '瘘口最大径；“巨大”记3.0；环周/分离/离断/1/2周记4.0；钟点跨度≥4小时且无尺寸记3.0', 'cm'),
    ('dehiscence', '描述含环周/全周/分离/离断（排除“未分离”）', '0/1'),
    ('leak_pod', '瘘发生日期−手术日期；<0 或 >1500 天视为录入错误记缺失', '天'),
    ('endo_delay_days', '首次内镜治疗日期−瘘发生日期；同上处理', '天'),
    ('early_leak_le7d', 'leak_pod ≤ 7', '0/1'),
    ('endo_within_30d', 'endo_delay_days ≤ 30', '0/1'),
    ('clip_any', '是否荷包缝合=1 或 描述/其他操作含夹子/OTSC/钛夹', '0/1'),
    ('stent', '是否支架 列', '0/1'),
    ('irrigation', '是否冲洗 列', '0/1'),
    ('any_active_therapy', '冲洗/夹闭/支架/置管/球囊/切开/氩气任一；其他操作为“未治疗”记0', '0/1'),
    ('modality', '0 仅诊断；1 冲洗/引流为主；2 夹子封闭±冲洗；3 支架±其他（层级：支架>夹子>冲洗）', '类别'),
    ('lars_cat / sex_fn_cat', '良好=0，一般=1，差/欠佳/不佳=2', '有序'),
    ('neoadj_RT', '术前治疗含放疗/TNT/CRT', '0/1'),
    ('protective_stoma', '首次手术方式含“造口”且非“还纳”', '0/1'),
], columns=['变量', '定义/编码规则', '单位'])
write_df(w, dic, title='变量字典')
wb.save(XLSX); print('saved', XLSX)

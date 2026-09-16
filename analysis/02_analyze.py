# -*- coding: utf-8 -*-
"""
Step 2: statistics.
 A) predictors of leak healing after endoscopic management (univariable + multivariable logistic,
    LASSO screening, bootstrap-corrected AUC, calibration, nomogram points)
 B) endoscopy-only vs surgical re-intervention (secondary stoma): bowel (LARS category) & sexual function
Input : coded.csv (patient level, outside repo)
Output: results/*.csv, figures/*.png, summary.json
"""
import sys, json, warnings, os
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings('ignore')
np.random.seed(2026)

IN, OUTDIR = sys.argv[1], sys.argv[2]
os.makedirs(f'{OUTDIR}/results', exist_ok=True); os.makedirs(f'{OUTDIR}/figures', exist_ok=True)
# CJK font
for f in ['Noto Sans CJK SC', 'Noto Sans CJK TC', 'WenQuanYi Zen Hei', 'SimHei', 'Microsoft YaHei', 'Source Han Sans SC']:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams['font.family'] = f; break
plt.rcParams['axes.unicode_minus'] = False
BLUE, ORANGE, AQUA, GRAY, TXT, TXT2 = '#2a78d6', '#eb6834', '#1baf7a', '#c9c8c2', '#0b0b0b', '#52514e'
SEQ = ['#86b6ef', '#3987e5', '#184f95']

d = pd.read_csv(IN)
c = d[d.in_cohort == 1].copy()
summary = {'n_total_rows': int(len(d)), 'n_cohort': int(len(c))}

# ------------------------------------------------------------------ A. descriptive
c['healed'] = c['healed'].astype(int)
cont = ['age', 'bmi', 'anast_cm', 'leak_size_cm', 'leak_pod', 'endo_delay_days', 'n_endoscopy', 'n_irrigation']
bina = ['sex_male', 'diabetes', 'smoking', 'low_anast_le5cm', 'leak_ge1cm', 'dehiscence', 'multiple_leaks',
        'drain_visible', 'necrosis_pus', 'stenosis_at_dx', 'early_leak_le7d', 'endo_within_14d', 'endo_within_30d',
        'neoadjuvant', 'neoadj_RT', 'protective_stoma', 'minimally_invasive', 'robotic', 'noses_pullthrough',
        'multivisceral', 'metastatic', 'node_pos', 'pT4', 'irrigation', 'clip_any', 'stent', 'drain_placement',
        'balloon_dilation', 'incision', 'any_active_therapy', 'second_stoma', 'adjuvant_chemo']
LAB = {'age': '年龄(岁)', 'bmi': 'BMI', 'anast_cm': '吻合口距肛缘(cm)', 'leak_size_cm': '瘘口最大径(cm)',
       'leak_pod': '瘘发生术后天数', 'endo_delay_days': '瘘→首次内镜治疗间隔(天)', 'n_endoscopy': '内镜次数',
       'n_irrigation': '冲洗次数', 'sex_male': '男性', 'diabetes': '糖尿病', 'smoking': '吸烟',
       'low_anast_le5cm': '低位吻合(≤5cm)', 'leak_ge1cm': '瘘口≥1cm', 'dehiscence': '吻合口分离/环周瘘',
       'multiple_leaks': '多发瘘口', 'drain_visible': '镜下见引流管外露', 'necrosis_pus': '坏死/脓苔/粪污',
       'stenosis_at_dx': '初诊合并狭窄', 'early_leak_le7d': '早期瘘(≤7天)', 'endo_within_14d': '瘘后14天内内镜治疗',
       'endo_within_30d': '瘘后30天内内镜治疗', 'neoadjuvant': '新辅助治疗', 'neoadj_RT': '新辅助放疗/TNT',
       'protective_stoma': '首次手术预防性造口', 'minimally_invasive': '腹腔镜/机器人', 'robotic': '机器人',
       'noses_pullthrough': 'NOSES/拖出/ISR', 'multivisceral': '联合脏器切除', 'metastatic': 'M1/IV期',
       'node_pos': '淋巴结阳性', 'pT4': 'T4', 'irrigation': '内镜冲洗', 'clip_any': '夹子/荷包缝合封闭',
       'stent': '支架置入', 'drain_placement': '内镜下置管引流', 'balloon_dilation': '球囊扩张', 'incision': '内镜下切开',
       'any_active_therapy': '任何积极内镜治疗', 'second_stoma': '二次造口(手术干预)', 'adjuvant_chemo': '辅助化疗',
       'site_colon': '结肠吻合(vs直肠)', 'stage_III_IV': 'III/IV期'}
c['site_colon'] = (c['site'] == 'colon').astype(float); c.loc[c['site'].isna(), 'site_colon'] = np.nan
c['stage_III_IV'] = c['stage'].map({'I/0': 0, 'II': 0, 'III': 1, 'IV': 1})
bina += ['site_colon', 'stage_III_IV']

rows = []
g1, g0 = c[c.healed == 1], c[c.healed == 0]
for v in cont:
    a, b = g1[v].dropna(), g0[v].dropna()
    p = stats.mannwhitneyu(a, b).pvalue if len(a) > 1 and len(b) > 1 else np.nan
    rows.append({'变量': LAB[v], '类型': '连续', 'n有值': int(c[v].notna().sum()),
                 '全体 中位数(IQR)': f'{c[v].median():.1f} ({c[v].quantile(.25):.1f}-{c[v].quantile(.75):.1f})',
                 '愈合组': f'{a.median():.1f} ({a.quantile(.25):.1f}-{a.quantile(.75):.1f}) n={len(a)}',
                 '未愈合组': f'{b.median():.1f} ({b.quantile(.25):.1f}-{b.quantile(.75):.1f}) n={len(b)}',
                 'P值(Mann-Whitney/Fisher)': round(p, 4)})
for v in bina:
    x = c[[v, 'healed']].dropna()
    if x[v].nunique() < 2 or len(x) < 10: continue
    ct = pd.crosstab(x[v], x['healed'])
    p = stats.fisher_exact(ct.values)[1] if ct.shape == (2, 2) else np.nan
    n1, n0 = (x.healed == 1).sum(), (x.healed == 0).sum()
    k1, k0 = int(x[(x[v] == 1) & (x.healed == 1)].shape[0]), int(x[(x[v] == 1) & (x.healed == 0)].shape[0])
    rows.append({'变量': LAB[v], '类型': '二分类', 'n有值': int(len(x)),
                 '全体 中位数(IQR)': f'{int((x[v]==1).sum())}/{len(x)} ({100*(x[v]==1).mean():.0f}%)',
                 '愈合组': f'{k1}/{n1} ({100*k1/n1:.0f}%)', '未愈合组': f'{k0}/{n0} ({100*k0/n0:.0f}%)',
                 'P值(Mann-Whitney/Fisher)': round(p, 4)})
tab1 = pd.DataFrame(rows); tab1.to_csv(f'{OUTDIR}/results/table1_by_healing.csv', index=False)

# modality vs outcome
mod = pd.crosstab(c['modality'], c['healed']); mod['愈合率%'] = (100 * mod[1] / mod.sum(axis=1)).round(0)
mod.to_csv(f'{OUTDIR}/results/table_modality.csv')
summary['modality'] = {k: {'n': int(mod.loc[k, 0] + mod.loc[k, 1]), 'healed': int(mod.loc[k, 1])} for k in mod.index}
summary['healed_overall'] = {'n': int(len(c)), 'healed': int(c.healed.sum())}
summary['endo_success_no_stoma'] = int(c.endo_success_no_stoma.sum())
summary['second_stoma'] = int(c.second_stoma.sum())

# ------------------------------------------------------------------ A2. univariable logistic
def uni_logit(df, y, x, per=None):
    dd = df[[y, x]].dropna()
    if dd[x].nunique() < 2 or len(dd) < 10: return None
    if per: dd[x] = dd[x] / per
    try:
        m = sm.Logit(dd[y], sm.add_constant(dd[x])).fit(disp=0, maxiter=200)
        OR, lo, hi = np.exp(m.params[x]), np.exp(m.conf_int().loc[x, 0]), np.exp(m.conf_int().loc[x, 1])
        p = m.pvalues[x]
        if not np.isfinite(hi) or hi > 1e4:  # separation -> penalized
            raise ValueError
    except Exception:
        m = sm.Logit(dd[y], sm.add_constant(dd[x])).fit_regularized(alpha=0.5, disp=0, L1_wt=0)
        OR = np.exp(m.params[x]); lo = hi = np.nan; p = np.nan
    return {'n': len(dd), 'OR': OR, 'lo': lo, 'hi': hi, 'p': p}

uni = []
cand = {'age': 10, 'bmi': None, 'anast_cm': None, 'leak_size_cm': None, 'leak_pod': 7, 'endo_delay_days': 30,
        'n_endoscopy': None}
for v, per in cand.items():
    r = uni_logit(c, 'healed', v, per)
    if r: uni.append({'变量': LAB[v] + (f'(每+{per})' if per else '(每+1)'), **r})
for v in bina:
    r = uni_logit(c, 'healed', v)
    if r: uni.append({'变量': LAB[v], **r})
uni = pd.DataFrame(uni)
uni['OR (95%CI)'] = uni.apply(lambda r: f"{r.OR:.2f} ({r.lo:.2f}-{r.hi:.2f})" if np.isfinite(r.lo) else f"{r.OR:.2f} (惩罚估计)", axis=1)
uni['P'] = uni.p.round(4)
uni.to_csv(f'{OUTDIR}/results/table2_univariable_logistic.csv', index=False)

# ------------------------------------------------------------------ A3. multivariable model
# pre-treatment / at-diagnosis predictors only (things known when endoscopic therapy starts)
pre_vars = ['age', 'sex_male', 'anast_cm', 'leak_size_cm', 'dehiscence', 'leak_pod', 'endo_delay_days',
            'neoadj_RT', 'protective_stoma', 'metastatic', 'site_colon', 'necrosis_pus', 'drain_visible',
            'multiple_leaks', 'stenosis_at_dx', 'early_leak_le7d', 'endo_within_30d']
# treatment variables
tx_vars = ['clip_any', 'stent', 'irrigation', 'drain_placement', 'any_active_therapy']
X = c[pre_vars + tx_vars].copy()
miss = X.isna().mean().round(2).to_dict(); summary['missing_pct_model_vars'] = miss
# simple imputation (median / mode) for modelling; flagged in report
for v in X.columns:
    X[v] = X[v].fillna(X[v].median())
y = c['healed'].values

# LASSO screening (standardized), 10-fold CV
sc = StandardScaler(); Xs = sc.fit_transform(X)
lcv = LogisticRegressionCV(Cs=30, cv=StratifiedKFold(10, shuffle=True, random_state=1), penalty='l1',
                           solver='liblinear', scoring='roc_auc', max_iter=2000).fit(Xs, y)
coef = pd.Series(lcv.coef_[0], index=X.columns)
lasso_sel = coef[coef != 0].sort_values(key=abs, ascending=False)
lasso_sel.to_csv(f'{OUTDIR}/results/lasso_coefficients.csv', header=['std_coef'])
summary['lasso_selected'] = {k: round(float(v), 3) for k, v in lasso_sel.items()}
summary['lasso_C'] = float(lcv.C_[0])

# Final parsimonious model: limited by events (38 non-healed) -> <=5 predictors.
# choose from LASSO-retained variables, prioritising clinical plausibility & univariable signal
# Candidate models were compared by repeated 10-fold CV AUC (see 02b_model_compare.py): the 4-variable binary
# model (B) performs ~as well as the log-time model (D) and is usable as a bedside score -> primary.
final_vars = ['dehiscence', 'early_leak_le7d', 'endo_within_30d', 'clip_any']
c['log_delay'] = np.log1p(c['endo_delay_days']); c['log_pod'] = np.log1p(c['leak_pod'])
LAB['log_delay'] = 'ln(1+瘘→内镜间隔天数)'; LAB['log_pod'] = 'ln(1+瘘发生术后天数)'
X['log_delay'] = c['log_delay'].fillna(c['log_delay'].median()).values
X['log_pod'] = c['log_pod'].fillna(c['log_pod'].median()).values
# check with LASSO: keep those retained; if LASSO retained additional strong ones, note them
Xf = sm.add_constant(X[final_vars])
mf = sm.Logit(y, Xf).fit(disp=0, maxiter=500)
ci = np.exp(mf.conf_int()); ors = np.exp(mf.params)
multi = pd.DataFrame({'变量': [LAB.get(v, v) for v in final_vars], 'β': mf.params[final_vars].round(3),
                      'OR': ors[final_vars].round(2), '95%CI低': ci.loc[final_vars, 0].round(2),
                      '95%CI高': ci.loc[final_vars, 1].round(2), 'P': mf.pvalues[final_vars].round(4)})
multi.loc[len(multi)] = ['截距', round(mf.params['const'], 3), np.nan, np.nan, np.nan, np.nan]
multi.to_csv(f'{OUTDIR}/results/table3_multivariable_logistic.csv', index=False)
summary['multi_model'] = multi.fillna('').to_dict('records')
summary['multi_llr_p'] = float(mf.llr_pvalue); summary['multi_pseudoR2'] = float(mf.prsquared)

# alternative model D (log-transformed timing)
alt_d = ['dehiscence', 'log_pod', 'log_delay', 'clip_any']
md = sm.Logit(y, sm.add_constant(X[alt_d])).fit(disp=0, maxiter=500)
altd = pd.DataFrame({'变量': [LAB.get(v, v) for v in alt_d], 'OR': np.exp(md.params[alt_d]).round(2),
                     'CI低': np.exp(md.conf_int().loc[alt_d, 0]).round(2), 'CI高': np.exp(md.conf_int().loc[alt_d, 1]).round(2),
                     'P': md.pvalues[alt_d].round(4)})
altd.to_csv(f'{OUTDIR}/results/table3d_model_D_logtime.csv', index=False)
summary['model_D'] = altd.to_dict('records'); summary['model_D_auc'] = round(roc_auc_score(y, md.predict(sm.add_constant(X[alt_d]))), 3)
# alternative: LASSO-selected full model refit (for comparison)
alt_vars = list(lasso_sel.index)
if alt_vars:
    ma = sm.Logit(y, sm.add_constant(X[alt_vars])).fit_regularized(alpha=0.05, disp=0, L1_wt=0)
    alt = pd.DataFrame({'变量': [LAB.get(v, v) for v in alt_vars], 'OR(岭惩罚)': np.exp(ma.params[alt_vars]).round(2)})
    alt.to_csv(f'{OUTDIR}/results/table3b_lasso_refit.csv', index=False)

# ------------------------------------------------------------------ A4. validation
p_app = mf.predict(Xf); auc_app = roc_auc_score(y, p_app)
# bootstrap optimism (Harrell)
B = 500; opt = []; slopes = []
Xnp = X[final_vars].values
for b in range(B):
    idx = np.random.randint(0, len(y), len(y))
    if len(set(y[idx])) < 2: continue
    try:
        mb = sm.Logit(y[idx], sm.add_constant(Xnp[idx])).fit(disp=0, maxiter=500)
    except Exception:
        continue
    pb = mb.predict(sm.add_constant(Xnp[idx])); po = mb.predict(sm.add_constant(Xnp))
    opt.append(roc_auc_score(y[idx], pb) - roc_auc_score(y, po))
    lp = np.log(po / (1 - po))
    try:
        slopes.append(sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1])
    except Exception:
        pass
auc_corr = auc_app - np.mean(opt)
# 10-fold CV
cvp = cross_val_predict(LogisticRegression(max_iter=1000, C=1e6), X[final_vars], y,
                        cv=StratifiedKFold(10, shuffle=True, random_state=7), method='predict_proba')[:, 1]
auc_cv = roc_auc_score(y, cvp)
# Hosmer-Lemeshow
def hl(yy, pp, g=8):
    q = pd.qcut(pp, g, labels=False, duplicates='drop'); obs = pd.Series(yy).groupby(q).sum()
    exp = pd.Series(pp).groupby(q).sum(); n = pd.Series(pp).groupby(q).count()
    chi = (((obs - exp) ** 2) / (exp * (1 - exp / n))).sum()
    return chi, 1 - stats.chi2.cdf(chi, len(obs) - 2)
hl_chi, hl_p = hl(y, p_app.values)
summary['validation'] = {'AUC_apparent': round(auc_app, 3), 'AUC_bootstrap_corrected': round(auc_corr, 3),
                         'optimism': round(float(np.mean(opt)), 3), 'AUC_10foldCV': round(auc_cv, 3),
                         'calibration_slope_bootstrap': round(float(np.mean(slopes)), 3),
                         'HL_chi2': round(hl_chi, 2), 'HL_p': round(hl_p, 3), 'Brier': round(brier_score_loss(y, p_app), 3),
                         'events_nonhealed': int((y == 0).sum()), 'EPV': round((y == 0).sum() / len(final_vars), 1)}
# ROC figure
fpr, tpr, _ = roc_curve(y, p_app); fpr2, tpr2, _ = roc_curve(y, cvp)
fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
ax.plot(fpr, tpr, color=BLUE, lw=2, label=f'表观 AUC={auc_app:.2f}')
ax.plot(fpr2, tpr2, color=ORANGE, lw=2, label=f'10折交叉验证 AUC={auc_cv:.2f}')
ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls='--')
ax.set_xlabel('1 - 特异度', color=TXT2); ax.set_ylabel('敏感度', color=TXT2)
ax.set_title(f'瘘口愈合预测模型 ROC（bootstrap校正 AUC={auc_corr:.2f}）', fontsize=10, color=TXT)
ax.legend(frameon=False); [ax.spines[s].set_visible(False) for s in ['top', 'right']]
plt.tight_layout(); plt.savefig(f'{OUTDIR}/figures/fig_roc.png'); plt.close()
# calibration figure
fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
q = pd.qcut(p_app, 6, labels=False, duplicates='drop')
cal = pd.DataFrame({'p': p_app.values, 'y': y, 'q': q}).groupby('q').agg(pm=('p', 'mean'), ym=('y', 'mean'), n=('y', 'size'))
ax.plot([0, 1], [0, 1], color=GRAY, ls='--', lw=1)
ax.plot(cal.pm, cal.ym, 'o-', color=BLUE, lw=2, ms=8)
for _, r in cal.iterrows(): ax.annotate(f'n={int(r.n)}', (r.pm, r.ym), textcoords='offset points', xytext=(6, -12), fontsize=8, color=TXT2)
ax.set_xlabel('预测愈合概率', color=TXT2); ax.set_ylabel('观察愈合比例', color=TXT2)
ax.set_title(f'校准曲线（Hosmer-Lemeshow P={hl_p:.2f}，斜率≈{np.mean(slopes):.2f}）', fontsize=10, color=TXT)
[ax.spines[s].set_visible(False) for s in ['top', 'right']]; plt.tight_layout(); plt.savefig(f'{OUTDIR}/figures/fig_calibration.png'); plt.close()

# forest plot (univariable, selected)
show = uni[uni['变量'].isin([LAB[v] for v in ['low_anast_le5cm', 'leak_ge1cm', 'dehiscence', 'multiple_leaks', 'necrosis_pus',
        'drain_visible', 'stenosis_at_dx', 'early_leak_le7d', 'endo_within_30d', 'neoadj_RT', 'protective_stoma',
        'metastatic', 'site_colon', 'clip_any', 'stent', 'irrigation', 'drain_placement', 'any_active_therapy',
        'second_stoma', 'diabetes', 'smoking', 'sex_male']])].dropna(subset=['lo']).sort_values('OR')
fig, ax = plt.subplots(figsize=(7, 0.32 * len(show) + 1.2), dpi=150)
yy = np.arange(len(show))
ax.axvline(1, color=GRAY, lw=1)
cols = [BLUE if (r.lo > 1 or r.hi < 1) else TXT2 for _, r in show.iterrows()]
ax.hlines(yy, show.lo, show.hi, color=cols, lw=2); ax.scatter(show.OR, yy, color=cols, s=36, zorder=3)
ax.set_yticks(yy); ax.set_yticklabels([f'{v}  (n={n})' for v, n in zip(show['变量'], show.n)], fontsize=8)
ax.set_xscale('log'); ax.set_xlabel('愈合的比值比 OR（95% CI，对数刻度）', color=TXT2)
ax.set_title('单变量 logistic 回归：瘘口愈合的相关因素', fontsize=10, color=TXT)
[ax.spines[s].set_visible(False) for s in ['top', 'right']]; ax.set_xlim(0.03, 40)
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0.05', '0.1', '0.2', '0.5', '1', '2', '5', '10', '20']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
plt.tight_layout(); plt.savefig(f'{OUTDIR}/figures/fig_forest_univariable.png'); plt.close()

# nomogram points table
beta = mf.params
ranges = {v: (0, 1) for v in final_vars}
contrib = {v: abs(beta[v]) * (ranges[v][1] - ranges[v][0]) for v in final_vars}
maxc = max(contrib.values())
nomo = []
for v in final_vars:
    lo, hi = ranges[v]
    for val in [0, 1]:
        pts = 100 * (beta[v] * (val - (lo if beta[v] > 0 else hi))) / maxc
        nomo.append({'变量': LAB[v], '取值': round(val, 1), '分值': round(pts, 0)})
nomo = pd.DataFrame(nomo); nomo.to_csv(f'{OUTDIR}/results/table4_nomogram_points.csv', index=False)
# total points -> probability mapping
lp_min = beta['const'] + sum(beta[v] * (ranges[v][0] if beta[v] > 0 else ranges[v][1]) for v in final_vars)
tp = np.linspace(0, 100 * sum(contrib.values()) / maxc, 13)
prob = 1 / (1 + np.exp(-(lp_min + tp * maxc / 100)))
pd.DataFrame({'总分': tp.round(0), '预测愈合概率': prob.round(2)}).to_csv(f'{OUTDIR}/results/table4b_points_to_probability.csv', index=False)
summary['nomogram_total_max'] = round(float(tp[-1]), 0)

# sensitivity: outcome = healed without secondary stoma
ys = c['endo_success_no_stoma'].astype(int).values
ms = sm.Logit(ys, Xf).fit(disp=0, maxiter=500)
sens = pd.DataFrame({'变量': [LAB.get(v, v) for v in final_vars], 'OR': np.exp(ms.params[final_vars]).round(2),
                     'CI低': np.exp(ms.conf_int().loc[final_vars, 0]).round(2), 'CI高': np.exp(ms.conf_int().loc[final_vars, 1]).round(2),
                     'P': ms.pvalues[final_vars].round(4)})
sens.to_csv(f'{OUTDIR}/results/table3c_sensitivity_success_without_stoma.csv', index=False)
summary['sens_auc'] = round(roc_auc_score(ys, ms.predict(Xf)), 3)

# ------------------------------------------------------------------ B. endoscopy vs surgery: function
c['group'] = np.where(c.second_stoma == 1, '手术组(二次造口±内镜)', '内镜组(无二次手术)')
fn_rows = []
for var, lab in [('lars_cat', 'LARS(排便功能)'), ('sex_fn_cat', '性生活评分')]:
    x = c[[var, 'group']].dropna()
    ct = pd.crosstab(x['group'], x[var]); ct.columns = ['良好', '一般', '差'][:ct.shape[1]]
    chi_p = stats.chi2_contingency(ct.values)[1]
    fe_p = stats.fisher_exact(pd.crosstab(x['group'], x[var] == 2).values)[1]
    mw_p = stats.mannwhitneyu(x[x.group.str.startswith('内镜')][var], x[x.group.str.startswith('手术')][var]).pvalue
    for g in ct.index:
        fn_rows.append({'结局': lab, '组别': g, 'n': int(ct.loc[g].sum()),
                        **{k: f'{int(ct.loc[g, k])} ({100*ct.loc[g, k]/ct.loc[g].sum():.0f}%)' for k in ct.columns},
                        'χ²P': round(chi_p, 4), 'Fisher P(差 vs 其他)': round(fe_p, 4), 'Mann-Whitney P(有序)': round(mw_p, 4)})
fn_tab = pd.DataFrame(fn_rows); fn_tab.to_csv(f'{OUTDIR}/results/table5_function_by_group.csv', index=False)
summary['function_table'] = fn_tab.to_dict('records')
summary['lars_sexfn_identical'] = {'identical': int((c.lars_raw == c.sexfn_raw).sum()),
                                   'both_present': int((c.lars_raw.notna() & c.sexfn_raw.notna()).sum())}

# adjusted: major LARS ~ group + anast_cm + neoadj_RT + age + sex (rectal anastomoses only)
r = c[(c.site == 'rectum')].copy()
r['surg'] = r.second_stoma; r['anast'] = r.anast_cm.fillna(r.anast_cm.median()); r['rt'] = r.neoadj_RT.fillna(0)
adj_rows = []
for yv, lab in [('lars_major', '重度LARS(差)'), ('sexfn_poor', '性功能差')]:
    dd = r[[yv, 'surg', 'anast', 'rt', 'age', 'sex_male']].dropna()
    m = smf.logit(f'{yv} ~ surg + anast + rt + age + sex_male', dd).fit(disp=0, maxiter=300)
    for v, name in [('surg', '手术组 vs 内镜组'), ('anast', '吻合口高度(每+1cm)'), ('rt', '新辅助放疗/TNT'), ('age', '年龄(每+1岁)'), ('sex_male', '男性')]:
        adj_rows.append({'结局': lab, '变量': name, 'aOR': round(np.exp(m.params[v]), 2),
                         'CI低': round(np.exp(m.conf_int().loc[v, 0]), 2), 'CI高': round(np.exp(m.conf_int().loc[v, 1]), 2),
                         'P': round(m.pvalues[v], 4), 'n': len(dd)})
adj = pd.DataFrame(adj_rows); adj.to_csv(f'{OUTDIR}/results/table6_function_adjusted.csv', index=False)
summary['function_adjusted'] = adj.to_dict('records')

# healed patients only (function is meaningful mostly after healing / with continuity)
h = c[c.healed == 1]
sub = pd.crosstab(h['group'], h['lars_cat']); sub.columns = ['良好', '一般', '差'][:sub.shape[1]]
sub['n'] = sub.sum(axis=1); sub.to_csv(f'{OUTDIR}/results/table5b_lars_healed_only.csv')
summary['lars_healed_only'] = sub.to_dict('index')
summary['lars_healed_only_p'] = round(stats.fisher_exact(pd.crosstab(h['group'], h['lars_cat'] == 2).values)[1], 4) if h.lars_cat.notna().sum() > 5 else None

# other secondary outcomes by group
sec = c.groupby('group').agg(n=('id', 'size'), 愈合=('healed', 'mean'), 造口还纳=('stoma_reversed', 'mean'),
                             内镜次数中位=('n_endoscopy', 'median'), 瘘口径中位cm=('leak_size_cm', 'median'),
                             吻合口分离比例=('dehiscence', 'mean'), 低位吻合比例=('low_anast_le5cm', 'mean'),
                             复发转移=('recurrence', 'mean'), 死亡=('died', 'mean')).round(2)
sec.to_csv(f'{OUTDIR}/results/table7_group_secondary.csv'); summary['group_secondary'] = sec.to_dict('index')
# reversal among surgery group
sg = c[c.second_stoma == 1]; summary['surgery_group_reversal'] = {'reversed': int((sg.stoma_reversed == 1).sum()), 'known': int(sg.stoma_reversed.notna().sum())}

# stacked bar figure: LARS by group
fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
x = c[['lars_cat', 'group']].dropna(); ct = pd.crosstab(x['group'], x['lars_cat'], normalize='index') * 100
labels = ['良好', '一般', '差']; left = np.zeros(len(ct))
for i, k in enumerate(sorted(ct.columns)):
    vals = ct[k].values
    ax.barh(ct.index, vals, left=left, color=SEQ[i], edgecolor='white', linewidth=2, label=labels[i], height=0.55)
    for j, v in enumerate(vals):
        if v > 8: ax.text(left[j] + v / 2, j, f'{v:.0f}%', ha='center', va='center', fontsize=9, color='white' if i > 0 else TXT)
    left += vals
ax.set_xlim(0, 100); ax.set_xlabel('患者比例 (%)', color=TXT2)
ax.set_title('术后排便功能（LARS 分级）：内镜组 vs 手术组', fontsize=10, color=TXT)
ax.legend(ncol=3, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.45))
[ax.spines[s].set_visible(False) for s in ['top', 'right']]
plt.tight_layout(); plt.savefig(f'{OUTDIR}/figures/fig_lars_by_group.png'); plt.close()

# healing by modality figure
fig, ax = plt.subplots(figsize=(6, 3), dpi=150)
mm = mod.copy(); mm['rate'] = mm[1] / (mm[0] + mm[1]) * 100
names = {'0_none/diagnostic': '仅诊断/未治疗', '1_irrigation/drain_only': '冲洗/引流为主', '2_clip_closure(+/-irrigation)': '夹子封闭±冲洗', '3_stent(+/-others)': '支架±其他'}
ax.barh([names[i] for i in mm.index], mm.rate, color=BLUE, height=0.55)
for j, (i, r_) in enumerate(mm.iterrows()): ax.text(r_.rate + 1, j, f'{int(r_[1])}/{int(r_[0]+r_[1])} ({r_.rate:.0f}%)', va='center', fontsize=9, color=TXT2)
ax.set_xlim(0, 110); ax.set_xlabel('瘘口愈合率 (%)', color=TXT2); ax.set_title('不同内镜治疗方式的愈合率', fontsize=10, color=TXT)
[ax.spines[s].set_visible(False) for s in ['top', 'right']]; plt.tight_layout(); plt.savefig(f'{OUTDIR}/figures/fig_modality.png'); plt.close()

json.dump(summary, open(f'{OUTDIR}/summary.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))

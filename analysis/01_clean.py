# -*- coding: utf-8 -*-
"""
Step 1: clean & code the anastomotic-leak endoscopic-treatment registry.
Input : raw xlsx (PHI, kept OUTSIDE the repo)
Output: coded.csv (de-identified, patient level; kept OUTSIDE the repo)
"""
import re, sys, math
import numpy as np, pandas as pd

RAW = sys.argv[1]
OUT = sys.argv[2]

df = pd.read_excel(RAW)
df.columns = [str(c).strip() for c in df.columns]
df = df.drop(columns=['姓名', '联系电话', '门诊号', '住院号'])

def s(x):
    return '' if pd.isna(x) else str(x).strip()

# ---------- dates ----------
def to_date(x):
    if pd.isna(x): return pd.NaT
    if isinstance(x, (pd.Timestamp,)): return x
    if hasattr(x, 'year') and not isinstance(x, str): return pd.Timestamp(x)
    t = str(x).strip()
    if re.fullmatch(r'\d{5}', t):                      # excel serial
        return pd.Timestamp('1899-12-30') + pd.Timedelta(days=int(t))
    if re.fullmatch(r'\d{5}\.0', t):
        return pd.Timestamp('1899-12-30') + pd.Timedelta(days=int(float(t)))
    if re.fullmatch(r'\d{8}', t):                      # 20251022
        return pd.Timestamp(f'{t[:4]}-{t[4:6]}-{t[6:]}')
    m = re.search(r'(\d{4})[-./年](\d{1,2})[-./月](\d{1,2})', t)
    if m:
        try: return pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except Exception: return pd.NaT
    m = re.search(r'(\d{4})[-./年](\d{1,2})', t)       # 2019年4
    if m:
        try: return pd.Timestamp(int(m.group(1)), int(m.group(2)), 15)
        except Exception: return pd.NaT
    return pd.NaT

out = pd.DataFrame()
out['id'] = df['序号']
out['sex_male'] = (df['性别'].map(s) == '男').astype(int)
out['age'] = df['年龄'].map(lambda x: float(re.sub(r'[^\d.]', '', s(x))) if re.search(r'\d', s(x)) else np.nan)

# ---------- comorbidity ----------
def yn(x):
    t = s(x)
    if t == '': return np.nan
    if t.startswith(('无', '否')) : return 0
    if t.startswith(('有', '是')) or '吸烟史' in t or '糖尿病' in t: return 1
    return np.nan
out['diabetes'] = df['糖尿病'].map(yn)
out['smoking'] = df['吸烟'].map(yn)
# fill diabetes from 备注/直肠肛管测压 free text
for col in ['备注', '直肠肛管测压']:
    mask = df[col].map(s).str.contains('糖尿病')
    out.loc[mask & out['diabetes'].isna(), 'diabetes'] = 1

def num(x):
    t = s(x)
    if '00:00:00' in t or t == '': return np.nan
    try: return float(t)
    except: return np.nan
out['height'] = df['身高'].map(num)
out['weight'] = df['体重'].map(num)
out['bmi'] = out['weight'] / (out['height']/100)**2

# ---------- tumour location / anastomosis height ----------
loc = df['肿瘤位置（1-高位，2、中位3、低位）'].map(s)
def tumour_site(t):
    if t == '': return np.nan
    if '直' in t: return 'rectum'
    if re.search(r'乙状|降结肠|横结肠|回盲|脾区|脾曲|结肠', t): return 'colon'
    return 'rectum'
out['site'] = loc.map(tumour_site)
# rectum level from text (1 high >10cm, 2 mid 5-10, 3 low <=5)
def rect_level(t):
    if t == '': return np.nan
    m = re.search(r'(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*cm', t)
    if m:
        d = (float(m.group(1)) + float(m.group(2))) / 2
    else:
        m = re.search(r'(\d+(?:\.\d+)?)\s*cm', t)
        d = float(m.group(1)) if m else None
    if d is not None:
        return 3 if d <= 5 else (2 if d <= 10 else 1)
    if re.search(r'低位|下段|中下段|中低位', t): return 3
    if re.search(r'中段|中位', t): return 2
    if re.search(r'上段|高位|直乙', t): return 1
    return np.nan
out['rect_level'] = loc.map(rect_level)

# anastomosis distance from anal verge (cm) from leak description
desc = df['瘘口描述'].map(s)
def anast_cm(t):
    m = re.search(r'(?:距肛缘|距肛门)约?\s*(\d+(?:\.\d+)?)\s*cm', t)
    if m: return float(m.group(1))
    m = re.search(r'进镜约?\s*(\d+(?:\.\d+)?)\s*cm见吻合口', t)
    if m: return float(m.group(1))
    m = re.search(r'直肠(\d+(?:\.\d+)?)cm处见吻合口', t)
    if m: return float(m.group(1))
    return np.nan
out['anast_cm'] = desc.map(anast_cm)
# fallback from tumour location text
def loc_cm(t):
    m = re.search(r'(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*cm', t)
    if m: return (float(m.group(1)) + float(m.group(2))) / 2
    m = re.search(r'(\d+(?:\.\d+)?)\s*cm', t)
    return float(m.group(1)) if m else np.nan
fb = loc.map(loc_cm)
out['anast_cm'] = out['anast_cm'].fillna(fb)
out['low_anast_le5cm'] = np.where(out['anast_cm'].isna(), np.nan, (out['anast_cm'] <= 5).astype(float))

# ---------- leak morphology ----------
def leak_size_cm(t):
    if t == '': return np.nan
    if re.search(r'环周|全周|分离约90|环腔2/3|部分离断|环周见多处', t): return 4.0
    if '巨大' in t: return 3.0
    sizes = []
    for m in re.finditer(r'(\d+(?:\.\d+)?)\s*(cm|mm)\s*(?:大小)?(?:瘘口|漏口|小孔|裂孔|窦道|可疑瘘口)', t):
        v = float(m.group(1)); v = v/10 if m.group(2) == 'mm' else v
        sizes.append(v)
    for m in re.finditer(r'瘘口[^。；]{0,12}?(\d+(?:\.\d+)?)\s*(cm|mm)', t):
        v = float(m.group(1)); v = v/10 if m.group(2) == 'mm' else v
        sizes.append(v)
    m = re.search(r'最大口径约(\d+)mm', t)
    if m: sizes.append(float(m.group(1))/10)
    if re.search(r'漏口约1/2|瘘口约1/2', t): sizes.append(4.0)
    m = re.search(r'(\d{1,2})\s*[-至]\s*(\d{1,2})点钟?方向', t)
    if m and not sizes:
        span = (int(m.group(2)) - int(m.group(1))) % 12
        if span >= 4: sizes.append(3.0)
    return max(sizes) if sizes else np.nan
out['leak_size_cm'] = desc.map(leak_size_cm)
def dehisc(t):
    if t == '': return np.nan
    t2 = t.replace('未分离', '')
    return int(bool(re.search(r'环周|全周|分离|离断|1/2|2/3', t2)))
out['dehiscence'] = desc.map(dehisc)
out['multiple_leaks'] = desc.map(lambda t: np.nan if t == '' else int(bool(re.search(r'多处|分别|2处|两处|双瘘口|各见|共见', t))))
out['drain_visible'] = desc.map(lambda t: np.nan if t == '' else int('引流管' in t))
out['necrosis_pus'] = desc.map(lambda t: np.nan if t == '' else int(bool(re.search(r'坏死|脓|污秽|粪', t))))
out['stenosis_at_dx'] = desc.map(lambda t: np.nan if t == '' else int(bool(re.search(r'狭窄|无法通过|通过困难', t))))
def leak_cat(v):
    if pd.isna(v): return np.nan
    return 'small<1cm' if v < 1 else ('medium1-2cm' if v < 2 else 'large>=2cm/dehiscence')
out.loc[(out['dehiscence'] == 1) & (out['leak_size_cm'].isna()), 'leak_size_cm'] = 4.0
out.loc[out['id'] == 183, ['leak_size_cm', 'multiple_leaks']] = [0.7, 1]   # from free-text in 初诊 column
out['leak_cat'] = out['leak_size_cm'].map(leak_cat)
out['leak_ge1cm'] = np.where(out['leak_size_cm'].isna(), np.nan, (out['leak_size_cm'] >= 1).astype(float))

# ---------- stage ----------
cstage = df['临床分期'].map(s); pstage = df['术后病理'].map(s)
def m1(t): return 1 if re.search(r'M1', t) else (0 if re.search(r'M[0xX]', t) else np.nan)
out['metastatic'] = [1 if (m1(a) == 1 or m1(b) == 1 or 'IV' in a or 'IV' in b or 'Ⅳ' in a or 'Ⅳ' in b)
                     else (0 if (m1(a) == 0 or m1(b) == 0) else np.nan) for a, b in zip(cstage, pstage)]
def n_pos(t):
    if re.search(r'N[1-2]|N\+', t): return 1
    if re.search(r'N0', t): return 0
    return np.nan
out['node_pos'] = [n_pos(b) if not pd.isna(n_pos(b)) else n_pos(a) for a, b in zip(cstage, pstage)]
def t4(t):
    if re.search(r'T4', t): return 1
    if re.search(r'T[0-3]|Tis', t): return 0
    return np.nan
out['pT4'] = [t4(b) if not pd.isna(t4(b)) else t4(a) for a, b in zip(cstage, pstage)]
def stage_group(a, b):
    t = b if b else a
    if not t: return np.nan
    if re.search(r'IV|Ⅳ|M1', t): return 'IV'
    if re.search(r'III|Ⅲ|N[12]|N\+', t): return 'III'
    if re.search(r'II|Ⅱ|T[34]N0', t): return 'II'
    if re.search(r'I|Ⅰ|0期|T[0-2]N0|Tis', t): return 'I/0'
    return np.nan
out['stage'] = [stage_group(a, b) for a, b in zip(cstage, pstage)]
out['ypT0_pCR'] = pstage.map(lambda t: 1 if re.search(r'ypT0|pCR', t) else (0 if t else np.nan))

# ---------- neoadjuvant / adjuvant ----------
pre = df['术前治疗'].map(s)
def neo(t):
    if t == '': return np.nan
    if t.startswith('无'): return 0
    return 1
out['neoadjuvant'] = pre.map(neo)
out['neoadj_RT'] = pre.map(lambda t: np.nan if t == '' else int(bool(re.search(r'放|TNT|tnt|crt|CRT', t))))
adj = df['辅助治疗'].map(s)
out['adjuvant_chemo'] = adj.map(lambda t: np.nan if t == '' else (0 if t.startswith('无') else 1))

# ---------- index operation ----------
op = df['手术方式'].map(s)
out['protective_stoma'] = op.map(lambda t: np.nan if t == '' else int(bool(re.search(r'造口', t)) and not bool(re.search(r'还纳', t))))
out['after_stoma_reversal'] = op.map(lambda t: np.nan if t == '' else int('还纳' in t))
out['minimally_invasive'] = op.map(lambda t: np.nan if t == '' else int(bool(re.search(r'腹腔镜|机器人', t))))
out['robotic'] = op.map(lambda t: np.nan if t == '' else int('机器人' in t))
out['noses_pullthrough'] = op.map(lambda t: np.nan if t == '' else int(bool(re.search(r'NOSES|拖出|ISR', t))))
out['multivisceral'] = op.map(lambda t: np.nan if t == '' else int(bool(re.search(r'子宫|膀胱|肝|卵巢|阴道|肾', t))))

# ---------- timing ----------
d_op = df['手术日期'].map(to_date)
d_leak = df['吻合口瘘发生日期'].map(to_date)
d_endo = df['肠镜治疗初诊时间'].map(to_date)
out['date_surgery'] = d_op; out['date_leak'] = d_leak; out['date_endo'] = d_endo
out['leak_pod'] = (d_leak - d_op).dt.days
out['endo_delay_days'] = (d_endo - d_leak).dt.days
# implausible values -> NaN (typos in registry)
out.loc[(out['leak_pod'] < 0) | (out['leak_pod'] > 1500), 'leak_pod'] = np.nan
out.loc[(out['endo_delay_days'] < 0) | (out['endo_delay_days'] > 1500), 'endo_delay_days'] = np.nan
out['early_leak_le7d'] = np.where(out['leak_pod'].isna(), np.nan, (out['leak_pod'] <= 7).astype(float))
out['endo_within_14d'] = np.where(out['endo_delay_days'].isna(), np.nan, (out['endo_delay_days'] <= 14).astype(float))
out['endo_within_30d'] = np.where(out['endo_delay_days'].isna(), np.nan, (out['endo_delay_days'] <= 30).astype(float))

# ---------- endoscopic treatment ----------
def cnt(x):
    t = s(x)
    try: return float(t)
    except: return np.nan
out['n_endoscopy'] = df['肠镜检查次数'].map(cnt)
out['irrigation'] = df['是否冲洗'].map(cnt)
out['n_irrigation'] = df['次数'].map(cnt)
out['clip_closure'] = df['是否荷包缝合'].map(cnt)
out['n_clip'] = df['次数.1'].map(cnt)
out['stent'] = df['是否支架'].map(cnt)
out['n_stent'] = df['次数.2'].map(cnt)
other = df['其他操作'].map(s)
allt = other + ' ' + desc
out['drain_placement'] = allt.map(lambda t: int(bool(re.search(r'引流管置入|置管|导管置入|肛管置入|肛管留置|胃肠管|经肛置管|安置引流|引流管置入', t))))
out['balloon_dilation'] = other.map(lambda t: int('球囊' in t))
out['incision'] = other.map(lambda t: int('切开' in t))
out['clip_any'] = ((out['clip_closure'] == 1) | allt.str.contains('夹子|OTSC|钛夹|软组织夹')).astype(int)
out['apc_or_cautery'] = other.map(lambda t: int(bool(re.search(r'氩气|电凝', t))))
out['no_endo_therapy'] = other.map(lambda t: int(bool(re.search(r'未治疗', t))))
out['any_active_therapy'] = ((out['irrigation'] == 1) | (out['clip_any'] == 1) | (out['stent'] == 1) |
                             (out['drain_placement'] == 1) | (out['balloon_dilation'] == 1) |
                             (out['incision'] == 1) | (out['apc_or_cautery'] == 1)).astype(int)
out.loc[out['no_endo_therapy'] == 1, 'any_active_therapy'] = 0
# Endo-therapy modality groups
def modality(r):
    if r['no_endo_therapy'] == 1 or r['any_active_therapy'] == 0: return '0_none/diagnostic'
    if r['stent'] == 1: return '3_stent(+/-others)'
    if r['clip_any'] == 1: return '2_clip_closure(+/-irrigation)'
    return '1_irrigation/drain_only'
out['modality'] = out.apply(modality, axis=1)

# ---------- outcome ----------
res = df['瘘口转归'].map(s)
def healed(t):
    if t == '': return np.nan
    if '未愈合' in t or '假性愈合' in t: return 0
    if '愈合' in t: return 1
    return 0
out['outcome_text'] = res
out['healed'] = res.map(healed)
out['healed_stenosis_or_sinus'] = res.map(lambda t: np.nan if t == '' else int(bool(re.search(r'狭窄|窦道|闭塞', t))))

sto = df['是否二次造口'].map(s); stoway = df['造口方式'].map(s)
def second_stoma(a, b):
    if a.startswith('是') or '外院' in a: return 1
    if a.startswith('否'): return 0
    if b and '还纳' not in b: return 1
    return np.nan
out['second_stoma'] = [second_stoma(a, b) for a, b in zip(sto, stoway)]
out.loc[out['second_stoma'].isna() & out['healed'].notna(), 'second_stoma'] = 0  # blank = no re-operation recorded
out['endo_success_no_stoma'] = np.where(out['healed'].isna(), np.nan,
                                        ((out['healed'] == 1) & (out['second_stoma'] == 0)).astype(float))
rev = df['是否还纳造口（1-是，2-否）'].map(s)
def reversal(t):
    if t == '': return np.nan
    if t.startswith(('是', '已', '1', '2022', '2023')) : return 1
    if t.startswith(('否', '未', '拟', '2', '0', '无')): return 0
    return np.nan
out['stoma_reversed'] = rev.map(reversal)
out['any_stoma'] = ((out['protective_stoma'] == 1) | (out['second_stoma'] == 1)).astype(int)

# ---------- oncologic ----------
rec = df['复发或转移时间（1-是，2-否）'].map(s)
def recur(t):
    if t == '': return np.nan
    if t.startswith(('2', '无', '0', '否')): return 0
    return 1
out['recurrence'] = rec.map(recur)
osx = df['os'].map(s)
out['died'] = osx.map(lambda t: np.nan if t == '' else int(bool(re.search(r'死亡|脑出血|脑疝', t))))

# ---------- function ----------
def fn(t):
    t = s(t)
    if t == '': return np.nan
    if t.startswith('良好'): return 0
    if t.startswith('一般'): return 1
    if re.match(r'差|欠佳|不佳', t): return 2
    return np.nan
out['lars_cat'] = df['lars评分'].map(fn)     # 0 good, 1 fair, 2 poor
out['sex_fn_cat'] = df['性生活评分'].map(fn)
out['lars_raw'] = df['lars评分'].map(s); out['sexfn_raw'] = df['性生活评分'].map(s)
out['lars_major'] = np.where(out['lars_cat'].isna(), np.nan, (out['lars_cat'] == 2).astype(float))
out['sexfn_poor'] = np.where(out['sex_fn_cat'].isna(), np.nan, (out['sex_fn_cat'] == 2).astype(float))
out['note'] = df['备注'].map(s)

# analysis cohort: had endoscopic evaluation/treatment with recorded outcome
out['in_cohort'] = (out['healed'].notna() & out['n_endoscopy'].notna()).astype(int)
out.to_csv(OUT, index=False)
print('rows', len(out), 'cohort', out['in_cohort'].sum())
print(out[out['in_cohort'] == 1][['healed', 'second_stoma', 'endo_success_no_stoma']].describe())

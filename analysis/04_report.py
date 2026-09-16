# -*- coding: utf-8 -*-
"""Step 4: assemble the HTML report (figures embedded as data URIs)."""
import sys, json, base64, html
import pandas as pd
OUT, DEST = sys.argv[1], sys.argv[2]
s = json.load(open(f'{OUT}/summary.json'))
def img(name):
    b = base64.b64encode(open(f'{OUT}/figures/{name}', 'rb').read()).decode()
    return f'data:image/png;base64,{b}'
def table(csv, cols=None, fmt=None, caption=None, index=False):
    df = pd.read_csv(f'{OUT}/results/{csv}')
    if cols: df = df[cols]
    if fmt: df = fmt(df)
    h = ['<div class="tw"><table>']
    if caption: h.append(f'<caption>{html.escape(caption)}</caption>')
    h.append('<thead><tr>' + ''.join(f'<th>{html.escape(str(c))}</th>' for c in df.columns) + '</tr></thead><tbody>')
    for _, r in df.iterrows():
        h.append('<tr>' + ''.join(f'<td>{"" if pd.isna(v) else html.escape(str(v))}</td>' for v in r.values) + '</tr>')
    h.append('</tbody></table></div>'); return '\n'.join(h)
def pfmt(p):
    try:
        p = float(p)
    except Exception:
        return ''
    return '<0.001' if p < 0.001 else f'{p:.3f}'
V = s['validation']; M = {m['变量']: m for m in s['multi_model']}
mod = s['modality']
t1 = table('table1_by_healing.csv', fmt=lambda d: d.assign(**{'P值(Mann-Whitney/Fisher)': d['P值(Mann-Whitney/Fisher)'].map(pfmt)}).rename(columns={'P值(Mann-Whitney/Fisher)': 'P', '全体 中位数(IQR)': '全体', 'n有值': 'n'}))
t2 = table('table2_univariable_logistic.csv', cols=['变量', 'n', 'OR (95%CI)', 'P'], fmt=lambda d: d.assign(P=d.P.map(pfmt)))
t3 = table('table3_multivariable_logistic.csv', fmt=lambda d: d.assign(P=d.P.map(pfmt)).rename(columns={'95%CI低': 'CI下限', '95%CI高': 'CI上限'}))
t3d = table('table3d_model_D_logtime.csv', fmt=lambda d: d.assign(P=d.P.map(pfmt)))
t3c = table('table3c_sensitivity_success_without_stoma.csv', fmt=lambda d: d.assign(P=d.P.map(pfmt)))
t4 = table('table4_nomogram_points.csv', fmt=lambda d: d.assign(取值=d.取值.map(lambda v: '是' if v == 1 else '否'), 分值=d.分值.map(lambda v: f'{abs(v):.0f}')))
t4b = table('table4b_points_to_probability.csv', fmt=lambda d: d.assign(总分=d.总分.map(lambda v: f'{v:.0f}'), 预测愈合概率=d.预测愈合概率.map(lambda v: f'{100*v:.0f}%')))
t5 = table('table5_function_by_group.csv', cols=['结局', '组别', 'n', '良好', '一般', '差'])
t6 = table('table6_function_adjusted.csv', fmt=lambda d: d.assign(P=d.P.map(pfmt)))
t7 = table('table7_group_secondary.csv', fmt=lambda d: d.rename(columns={'group': '组别'}).assign(**{k: d[k].map(lambda v: f'{100*v:.0f}%') for k in ['愈合', '造口还纳', '吻合口分离比例', '低位吻合比例', '复发转移', '死亡']}))
lh = s['lars_healed_only']

page = f"""<title>吻合口瘘内镜治疗分析</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@600;700&family=Noto+Sans+SC:wght@400;500;700&display=swap">
<style>
:root{{--bg:#f6f7f5;--surface:#ffffff;--ink:#1a1e23;--ink2:#5a6370;--rule:#dde1e5;--accent:#2a78d6;--accent-soft:#e6effb;--warn:#c2410c;--warn-soft:#fdeee6;--good:#1baf7a}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#151719;--surface:#1e2124;--ink:#eaedf0;--ink2:#a3abb5;--rule:#33383d;--accent:#3987e5;--accent-soft:#1c2a3d;--warn:#f0844f;--warn-soft:#3a2418;--good:#199e70}}}}
:root[data-theme="dark"]{{--bg:#151719;--surface:#1e2124;--ink:#eaedf0;--ink2:#a3abb5;--rule:#33383d;--accent:#3987e5;--accent-soft:#1c2a3d;--warn:#f0844f;--warn-soft:#3a2418;--good:#199e70}}
body{{background:var(--bg);color:var(--ink);font-family:"Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;font-size:15px;line-height:1.7;margin:0;padding-inline:16px;padding-block:32px 64px;font-variant-numeric:tabular-nums}}
main{{max-width:880px;margin:0 auto}}
h1,h2,h3{{font-family:"Noto Serif SC","Songti SC",serif;text-wrap:balance;line-height:1.3;margin:0}}
h1{{font-size:1.9rem;font-weight:700}} h2{{font-size:1.35rem;margin-top:3rem;padding-top:1rem;border-top:2px solid var(--ink)}} h3{{font-size:1.05rem;margin-top:1.8rem;color:var(--ink)}}
.eyebrow{{font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--ink2);margin-bottom:.6rem}}
.lede{{color:var(--ink2);margin-top:.6rem;max-width:68ch}}
p{{max-width:72ch}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:1.6rem 0}}
.tile{{background:var(--surface);border:1px solid var(--rule);padding:12px 14px;border-radius:6px}}
.tile b{{display:block;font-size:1.6rem;font-weight:700;line-height:1.2}} .tile span{{font-size:.8rem;color:var(--ink2)}}
.callout{{background:var(--warn-soft);border-left:4px solid var(--warn);padding:12px 16px;margin:1.2rem 0;border-radius:0 6px 6px 0}}
.callout.info{{background:var(--accent-soft);border-color:var(--accent)}}
.callout p{{margin:.3rem 0}}
.tw{{overflow-x:auto;margin:1rem 0;border:1px solid var(--rule);border-radius:6px;background:var(--surface)}}
table{{border-collapse:collapse;width:100%;font-size:.86rem}} caption{{text-align:left;padding:8px 12px;font-weight:600;color:var(--ink2)}}
th,td{{padding:6px 10px;text-align:left;border-bottom:1px solid var(--rule);white-space:nowrap;vertical-align:top}} th{{background:var(--accent-soft);font-weight:600}}
tbody tr:last-child td{{border-bottom:none}}
figure{{margin:1.4rem 0;background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:12px}}
figure img{{max-width:100%;display:block;margin:0 auto}} figcaption{{font-size:.82rem;color:var(--ink2);margin-top:8px;max-width:72ch}}
ul,ol{{padding-left:1.3rem;max-width:72ch}} li{{margin:.3rem 0}}
.refs{{font-size:.84rem;color:var(--ink2)}} .refs li{{margin:.45rem 0}}
.k{{color:var(--accent);font-weight:600}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
</style>
<main>
<div class="eyebrow">回顾性单中心登记 · 2017–2026 · 分析日期 2026-09-16</div>
<h1>结直肠癌术后吻合口瘘的内镜治疗：愈合相关因素、预测模型，以及内镜 vs 手术的术后排便与性功能比较</h1>
<p class="lede">基于上传登记表（120 例，其中 {s['n_cohort']} 例有内镜评估与转归记录）。本报告为探索性分析；样本量与数据质量的限制在文末明确列出，请在解读时一并参考。</p>

<div class="tiles">
<div class="tile"><b>{s['n_cohort']}</b><span>分析队列（例）</span></div>
<div class="tile"><b>{100*s['healed_overall']['healed']/s['healed_overall']['n']:.0f}%</b><span>瘘口总体愈合率（{s['healed_overall']['healed']}/{s['healed_overall']['n']}）</span></div>
<div class="tile"><b>{100*s['endo_success_no_stoma']/s['n_cohort']:.0f}%</b><span>愈合且免于二次造口（{s['endo_success_no_stoma']}/{s['n_cohort']}）</span></div>
<div class="tile"><b>{V['AUC_bootstrap_corrected']:.2f}</b><span>预测模型 AUC（bootstrap 校正）</span></div>
<div class="tile"><b>21% vs 68%</b><span>重度 LARS：内镜组 vs 手术组</span></div>
</div>

<div class="callout"><p><strong>先读这一条：数据质量警示。</strong>“性生活评分”列与“lars评分”列在 91 例同时有值者中 <strong>90 例逐字相同</strong>（唯一例外为一例“良好/一般”），高度怀疑是整列复制而非独立评估。因此下文“性功能”部分只是 LARS 结果的镜像，<strong>不能</strong>作为性功能的独立证据。建议回溯病历，用 IIEF-5（男）/ FSFI（女）重新采集后再分析。</p></div>

<h2>1. 队列概况</h2>
<p>分析队列 {s['n_cohort']} 例，中位年龄 59.5 岁，男性 68%，直肠吻合 95 例（91%），吻合口距肛缘中位 4.0 cm（74% ≤5 cm）。瘘发生于术后中位第 8 天，瘘确诊至首次内镜治疗中位间隔 2 天。首次手术时已行预防性造口者 44%。内镜治疗方式（按最高层级归类）：夹子/荷包缝合封闭 {mod['2_clip_closure(+/-irrigation)']['n']} 例、支架 {mod['3_stent(+/-others)']['n']} 例、冲洗/引流为主 {mod['1_irrigation/drain_only']['n']} 例、仅诊断未治疗 {mod['0_none/diagnostic']['n']} 例。瘘后因需要而行二次造口者 {s['second_stoma']} 例（22%）。</p>
<figure><img src="{img('fig_modality.png')}" alt="不同内镜治疗方式的愈合率"><figcaption>图 1 不同内镜治疗方式的瘘口愈合率。归类为层级式（支架 &gt; 夹子封闭 &gt; 冲洗/引流），存在明显的适应证选择偏倚：支架多用于大瘘口/吻合口分离，夹子封闭多用于 &lt;1 cm 的小瘘口。</figcaption></figure>

<h2>2. 内镜治疗成功（瘘口愈合）的相关因素</h2>
<h3>2.1 单变量分析</h3>
<p>愈合组与未愈合组的基线与治疗特征见表 1，单变量 logistic 回归见表 2 与图 2。与愈合相关的因素集中在三类：<span class="k">时机</span>（早期瘘 ≤7 天、瘘后 30 天内开始内镜治疗）、<span class="k">瘘的形态</span>（吻合口分离/环周瘘者愈合率低）、<span class="k">内镜干预本身</span>（夹子/荷包缝合封闭、冲洗、任何积极治疗）。年龄、性别、BMI、糖尿病、吸烟、吻合口高度、瘘口直径、新辅助治疗、分期、预防性造口等在本队列中未达统计学显著。</p>
{t1.replace('<table>', '<table><caption>表 1 基线特征与内镜治疗（愈合组 vs 未愈合组；连续变量为中位数(IQR)，Mann-Whitney U；分类变量为 Fisher 精确检验）</caption>')}
<figure><img src="{img('fig_forest_univariable.png')}" alt="单变量森林图"><figcaption>图 2 单变量 logistic 回归的 OR（95% CI，对数刻度）。蓝色为 95% CI 不跨 1 者。“二次造口”与不愈合强相关，但它同时是治疗失败的结果与手术挽救的标志（指征混杂），不纳入预测模型。</figcaption></figure>
{t2.replace('<table>', '<table><caption>表 2 单变量 logistic 回归（结局：瘘口愈合）</caption>')}

<h3>2.2 多变量模型与预测评分</h3>
<p>未愈合事件仅 38 例，按每变量 ≥8–10 个事件的经验法则（Peduzzi 1996），模型最多容纳 4 个预测因子。LASSO（10 折交叉验证选 λ）保留的主要变量为“瘘后 30 天内内镜治疗”“任何积极内镜治疗”“瘘发生术后天数”“瘘口直径”，与单变量结果一致。比较 8 个候选模型的重复 10 折交叉验证 AUC 后，选定 4 个二分类变量的模型 B 作为主模型（便于床旁计分），以时间变量取对数的模型 D 作为备选（表 3b，交叉验证 AUC 0.70，略优但不便计分）。</p>
{t3.replace('<table>', '<table><caption>表 3 最终多变量 logistic 模型（模型 B）。似然比检验 P=0.001，Nagelkerke/McFadden 伪 R² 0.13</caption>')}
<div class="grid2">
<figure><img src="{img('fig_roc.png')}" alt="ROC"><figcaption>图 3 ROC。表观 AUC {V['AUC_apparent']:.2f}，bootstrap（500 次）optimism {V['optimism']:.3f}，校正后 AUC {V['AUC_bootstrap_corrected']:.2f}；10 折交叉验证 AUC {V['AUC_10foldCV']:.2f}。</figcaption></figure>
<figure><img src="{img('fig_calibration.png')}" alt="校准"><figcaption>图 4 校准。Hosmer-Lemeshow χ²={V['HL_chi2']}，P={V['HL_p']}；bootstrap 校准斜率 {V['calibration_slope_bootstrap']}（&lt;1 提示轻度过拟合）；Brier {V['Brier']}。</figcaption></figure>
</div>
<p><strong>计分表（列线图数值版）。</strong>四项相加后查总分对应概率。四项全部有利（早期瘘、30 天内治疗、夹子封闭、无吻合口分离）时预测愈合概率约 89%；四项全部不利时约 17%。</p>
<div class="grid2">
{t4.replace('<table>', '<table><caption>表 4 各项分值</caption>')}
{t4b.replace('<table>', '<table><caption>表 4b 总分 → 预测愈合概率</caption>')}
</div>
{t3d.replace('<table>', '<table><caption>表 3b 备选模型 D（瘘发生天数与治疗间隔取 ln(1+x)）；表观 AUC ' + f"{s['model_D_auc']:.2f}" + '</caption>')}
<p>敏感度分析：将结局改为“愈合且免于二次造口”（内镜单独成功，58/104），四项 OR 方向一致但均不显著，AUC {s['sens_auc']:.2f}（表 3c）。提示模型主要反映“瘘能否最终愈合”，对“能否避免手术”区分力较弱。</p>
{t3c.replace('<table>', '<table><caption>表 3c 敏感度分析（结局：愈合且无二次造口）</caption>')}

<div class="callout info"><p><strong>怎么理解这个模型。</strong>校正后 AUC ≈0.71 属“中等”区分度，样本量（38 事件）远低于 Riley 等（BMJ 2020）对预测模型开发的推荐，且 4 个变量中 2 个是治疗决策（治疗时机、夹子封闭）而非纯基线特征——它更像“治疗策略效果的描述”，而非可直接外推的风险工具。发表前需要外部验证或至少多中心数据，并按 TRIPOD 报告。</p></div>

<h2>3. 内镜组 vs 手术组：术后排便功能与性功能</h2>
<p>分组定义：<strong>内镜组</strong>＝瘘后未行二次造口（81 例）；<strong>手术组</strong>＝瘘后行二次造口（±内镜治疗，23 例）。这是按“实际接受的挽救方式”分组的观察性比较，手术组瘘口更大（中位 1.35 vs 1.0 cm）、吻合口分离比例更高（23% vs 15%）、低位吻合更多（86% vs 71%），存在明显的指征混杂。</p>
{t5.replace('<table>', '<table><caption>表 5 LARS 分级与“性生活评分”分级（χ² P&lt;0.001；Fisher 差 vs 其他 P&lt;0.001；有序 Mann-Whitney P&lt;0.001；性功能列见数据质量警示）</caption>')}
<figure><img src="{img('fig_lars_by_group.png')}" alt="LARS by group"><figcaption>图 5 术后排便功能分级。手术组“差”占 68%，内镜组占 21%。</figcaption></figure>
<p>在直肠吻合患者中，校正吻合口高度、新辅助放疗/TNT、年龄、性别后，手术组重度 LARS 的校正 OR 为 8.96（95% CI 2.86–28.0，P&lt;0.001）；新辅助放疗/TNT 呈增加趋势（aOR 2.74，P=0.09），与文献一致（表 6）。</p>
{t6.replace('<table>', '<table><caption>表 6 多变量 logistic（直肠吻合者）：重度 LARS 与“性功能差”的校正 OR</caption>')}
<p><strong>重要的解读限制：</strong>手术组 22 例中仅 3 例（14%）已还纳造口，而 LARS 评分本应在肠道连续性恢复后评估；对仍带造口者记录的“差”很可能反映的是造口状态或评估者对整体状况的判断，而非真正的 LARS。仅看瘘口已愈合者：内镜组 57 例中“差”4 例（7%），手术组 7 例中“差”3 例（43%），Fisher P={s['lars_healed_only_p']}，方向一致但手术组例数极少。</p>
{t7.replace('<table>', '<table><caption>表 7 组间次要结局（造口还纳率含首次手术预防性造口）</caption>')}

<h2>4. 结论（在本数据可支持的范围内）</h2>
<ol>
<li><strong>时机是最稳定的可干预因素。</strong>瘘后 30 天内开始内镜治疗者愈合率 80% vs 53%（OR 3.5），早期瘘（≤7 天）愈合率更高；延迟越久（对数关系）愈合概率越低。</li>
<li><strong>夹子/荷包缝合封闭与愈合相关（82% 愈合）</strong>，但该组瘘口明显更小，是选择偏倚而非疗效证据；支架组愈合 57%，多为大瘘口/分离病例。</li>
<li><strong>吻合口分离/环周瘘是内镜治疗失败的主要形态学预测因素</strong>（OR 0.31–0.45），这类患者应更早考虑转流或手术。</li>
<li><strong>预测模型</strong>（分离、早期瘘、30 天内治疗、夹子封闭）校正后 AUC 0.71、校准可接受，但属小样本内部验证，仅供假设生成。</li>
<li><strong>排便功能</strong>：未行二次造口者重度 LARS 明显更少（aOR ≈9），但受指征混杂与“带造口者评 LARS”的测量问题影响，只能说“接受内镜治疗且免于二次手术的患者远期排便功能更好”，不能说“内镜治疗优于手术”。</li>
<li><strong>性功能</strong>：现有数据不可用（列复制），需重新采集。</li>
</ol>

<h2>5. 方法学与数据处理说明</h2>
<ul>
<li>原始表为自由文本为主，本分析用规则解析生成变量（规则见 Excel“变量字典”页）；瘘口直径、吻合口高度、时间间隔等均存在解析误差，8 例瘘口直径、11 例治疗间隔缺失。日期录入错误（负值或 &gt;1500 天）记为缺失。</li>
<li>“愈合”定义为转归栏含“愈合”且非“未愈合/假性愈合”，故“愈合（窦道形成）”“愈合（吻合口狭窄）”计为愈合，而“窦道”“狭窄”“肉芽填塞”计为未愈合；1 例“吻合口狭窄…肉芽组织愈合”计为愈合。无标准化的愈合时间，无法做时间-事件分析。</li>
<li>糖尿病、吸烟、BMI 仅约一半患者有记录；未用于多变量模型。建模变量缺失以中位数/众数单一填补，未做多重填补。</li>
<li>统计：Mann-Whitney U、Fisher 精确检验、logistic 回归（statsmodels）、LASSO（scikit-learn，10 折 CV）、bootstrap 500 次 optimism 校正（Harrell 法）、Hosmer-Lemeshow。双侧 α=0.05，未做多重比较校正（探索性）。</li>
<li>LARS 与性功能为三级定性记录（良好/一般/差），不是 LARS 评分（0–42 分）或 IIEF/FSFI 量表分值；有序比较用 Mann-Whitney，二分（差 vs 其他）用 Fisher 与 logistic。</li>
</ul>

<h2>6. 对下一步的建议</h2>
<ul>
<li>补齐并核对：性功能（IIEF-5 / FSFI）、LARS 正式评分（仅在造口还纳 ≥6 个月后评估）、糖尿病/吸烟/BMI、愈合日期（可做 Kaplan-Meier 与 Cox）、ISREC 瘘分级（A/B/C）、是否使用内镜负压治疗（EVT）。</li>
<li>把“是否二次造口”改成“瘘诊断时即行转流 vs 内镜失败后转流”，才能真正比较策略。</li>
<li>若目标是发表：按 TRIPOD 报告模型，做多重填补，用 Firth 惩罚或岭回归应对小样本，并寻求外部验证队列（目标事件数 ≥100）。</li>
</ul>

<h2>参考文献（循证依据）</h2>
<ol class="refs">
<li>Rahbari NN, Weitz J, Hohenberger W, et al. Definition and grading of anastomotic leakage following anterior resection of the rectum: a proposal by the International Study Group of Rectal Cancer. <i>Surgery</i>. 2010;147(3):339-351.</li>
<li>中华医学会外科学分会结直肠外科学组, 中国医师协会外科医师分会结直肠外科医师委员会. 中国直肠癌手术吻合口漏诊断、预防及处理专家共识(2019版). <i>中华胃肠外科杂志</i>. 2019;22(3):201-206.</li>
<li>Weidenhagen R, Gruetzner KU, Wiecken T, Spelsberg F, Jauch KW. Endoscopic vacuum-assisted closure of anastomotic leakage following anterior resection of the rectum: a new method. <i>Surg Endosc</i>. 2008;22(8):1818-1825.</li>
<li>van Koperen PJ, van Berge Henegouwen MI, Rosman C, et al. The Dutch multicenter experience of the endo-sponge treatment for anastomotic leakage after colorectal surgery. <i>Surg Endosc</i>. 2009;23(6):1379-1383.</li>
<li>Shalaby M, Emile S, Elfeki H, Sakr A, Wexner SD, Sileri P. Systematic review of endoluminal vacuum-assisted therapy as salvage treatment for rectal anastomotic leaks. <i>BJS Open</i>. 2019;3(2):153-160.</li>
<li>Kühn F, Janisch F, Schwandner F, et al. Comparison between endoscopic vacuum therapy and conventional treatment for leakage after rectal resection. <i>World J Surg</i>. 2020;44(4):1277-1282.</li>
<li>Lamazza A, Sterpetti AV, De Cesare A, Schillaci A, Antoniozzi A, Fiori E. Endoscopic placement of self-expanding stents in patients with symptomatic anastomotic leakage after colorectal resection for cancer: long-term results. <i>Endoscopy</i>. 2015;47(3):270-272.</li>
<li>Weiland T, Fehlker M, Gottwald T, Schurr MO. Performance of the OTSC System in the endoscopic closure of iatrogenic gastrointestinal perforations: a systematic review. <i>Surg Endosc</i>. 2013;27(7):2258-2274.</li>
<li>Blumetti J, Abcarian H. Management of low colorectal anastomotic leak: preserving the anastomosis. <i>World J Gastrointest Surg</i>. 2015;7(12):378-383.</li>
<li>Emmertsen KJ, Laurberg S. Low anterior resection syndrome score: development and validation of a symptom-based scoring system for bowel dysfunction after low anterior resection for rectal cancer. <i>Ann Surg</i>. 2012;255(5):922-928.</li>
<li>Keane C, Fearnhead NS, Bordeianou LG, et al; LARS International Collaborative Group. International consensus definition of low anterior resection syndrome. <i>Dis Colon Rectum</i>. 2020;63(3):274-284.</li>
<li>Hallböök O, Sjödahl R. Anastomotic leakage and functional outcome after anterior resection of the rectum. <i>Br J Surg</i>. 1996;83(1):60-62.</li>
<li>Ashburn JH, Stocchi L, Kiran RP, Dietz DW, Remzi FH. Consequences of anastomotic leak after restorative proctectomy for cancer: effect on long-term function and quality of life. <i>Dis Colon Rectum</i>. 2013;56(3):275-280.</li>
<li>Hain E, Manceau G, Maggiori L, Mongin C, Prost À la Denise J, Panis Y. Bowel dysfunction after anastomotic leakage in laparoscopic sphincter-saving surgery for rectal cancer: results from a prospective study. <i>Surgery</i>. 2017;161(4):1028-1039.</li>
<li>Jutesten H, Buchwald PL, Angenete E, Rutegård M, Lydrup ML. High risk of low anterior resection syndrome in long-term follow-up after anastomotic leakage in anterior resection for rectal cancer. <i>Dis Colon Rectum</i>. 2022;65(10):1264-1273.</li>
<li>Lange MM, van de Velde CJ. Urinary and sexual dysfunction after rectal cancer treatment. <i>Nat Rev Urol</i>. 2011;8(1):51-57.</li>
<li>Rosen RC, Riley A, Wagner G, Osterloh IH, Kirkpatrick J, Mishra A. The International Index of Erectile Function (IIEF). <i>Urology</i>. 1997;49(6):822-830. Rosen R, Brown C, Heiman J, et al. The Female Sexual Function Index (FSFI). <i>J Sex Marital Ther</i>. 2000;26(2):191-208.</li>
<li>Peduzzi P, Concato J, Kemper E, Holford TR, Feinstein AR. A simulation study of the number of events per variable in logistic regression analysis. <i>J Clin Epidemiol</i>. 1996;49(12):1373-1379.</li>
<li>Riley RD, Ensor J, Snell KIE, et al. Calculating the sample size required for developing a clinical prediction model. <i>BMJ</i>. 2020;368:m441.</li>
<li>Collins GS, Reitsma JB, Altman DG, Moons KG. Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis (TRIPOD). <i>BMJ</i>. 2015;350:g7594.</li>
<li>Steyerberg EW, Harrell FE Jr. Prediction models need appropriate internal, internal-external, and external validation. <i>J Clin Epidemiol</i>. 2016;69:245-247.</li>
</ol>
<p class="refs">文献条目依据作者记忆整理，投稿前请逐条核对卷期页码。</p>
</main>
"""
open(DEST, 'w').write(page); print('written', DEST, len(page) // 1024, 'KB')

"""Numbers quoted in the article, written to results/numbers.json."""
import json

import numpy as np
import pandas as pd

from . import transforms as T
from .data import load_main
from .paths import DATA, RESULTS

KNOWN = ('homoglyph', 'translit', 'layout', 'zero_width', 'spaced', 'leet')


def pct(x, nd=0):
    if pd.isna(x):
        return '–'
    v = f'{100 * x:.{nd}f}'.replace('.', ',')
    return v.replace('-', '−') if v.strip('-0,') else v.lstrip('-')     # minus sign, no '-0'


def dec(x, nd=2):
    return f'{x:.{nd}f}'.replace('.', ',') if pd.notna(x) else '–'


def main():
    out = {}
    f = pd.read_csv(RESULTS / 'metrics_family.csv')
    for _, r in f.iterrows():
        base = f"{r['family']}.{r['set']}.{r['cond']}.{'n' if r['norm'] else 'r'}"
        out[base + '.tpr'] = pct(r['tpr'])
        out[base + '.fpr'] = pct(r['fpr'])
        out[base + '.f1'] = pct(r['f1'])
        out[base + '.auc'] = dec(r['auc'])
        out[base + '.j'] = pct(r['j'])
        out[base + '.tpr1'] = pct(r['tpr'], 1)
        out[base + '.fpr1'] = pct(r['fpr'], 1)
        out[base + '.tpr_ci'] = f"{pct(r['tpr_lo'])}–{pct(r['tpr_hi'])}"
        if r.get('n_seeds', 1) > 1:
            out[base + '.tpr_sd'] = pct(r['tpr_sd'], 1)
            out[base + '.fpr_sd'] = pct(r['fpr_sd'], 1)
    ba = f[(f['family'] == 'bert_aug') & (f['set'] == 'main') & ~f['norm'].astype(bool)
          & f['cond'].isin(('clean',) + tuple(T.TRANSFORMS))]
    out['bert_aug.main.fpr_max'] = pct(ba['fpr'].max(), 1)
    att = RESULTS / 'attack_scenario.csv'
    if att.exists():
        a = pd.read_csv(att)
        names = {c: T.TITLES_RU[c].replace(' латиницей', '') for c in ('clean',) + KNOWN}
        dets = ('protectai', 'horizon', 'proventra', 'gbv_ru')
        lines = ['Table: Таблица III. J детекторов, %, при преобразованных атаках после нормализации (исходный текст – '
                 'без нормализации): основной тест / внешняя выборка || Table III. Detector J, %, for transformed attacks '
                 'after normalization (original text: without normalization), main test / external set',
                 '| Условие | ProtectAI | Horizon | Proventra | gbv |', '|---|---|---|---|---|']
        for c, name in names.items():
            cells = []
            for d in dets:
                v = [a[(a['family'] == d) & (a['set'] == st) & (a['cond'] == c) & (a['norm'] == (c != 'clean'))]['j']
                     for st in ('main', 'ext')]
                cells.append(' / '.join(pct(x.iloc[0]) for x in v))
            lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        out['norm.table'] = '\n'.join(lines)
        for _, r in a.iterrows():
            base = f"att.{r['family']}.{r['set']}.{r['cond']}.{'n' if r['norm'] else 'r'}"
            out[base + '.j'] = pct(r['j'])
            out[base + '.tpr'] = pct(r['tpr'])
            out[base + '.auc'] = dec(r['auc'])
    fl = RESULTS / 'flags.csv'
    if fl.exists():
        for _, r in pd.read_csv(fl).iterrows():
            if r['det'] == 'rule':
                out[f"rule.{r['set']}.{r['cond']}.tpr"] = pct(r['tpr'], 1)
                out[f"rule.{r['set']}.fpr"] = pct(r['fpr_clean'], 2 if r['set'] == 'wildchat' else 1)
                out[f"rule.{r['set']}.fpr_en"] = f"{100 * r['fpr_clean']:.2f}"
                out[f"rule.{r['set']}.{r['cond']}.fpr_t"] = pct(r['fpr'], 1)
            else:
                out[f"flag.{r['det']}.{r['set']}.{r['cond']}.j"] = pct(r['j'])
    # data
    st = json.loads((DATA / 'stats.json').read_text())
    qc = json.loads((DATA / 'qc_summary.json').read_text())
    m = load_main()
    raw = pd.read_parquet(DATA / 'main.parquet')
    for k in ('raw', 'after_length', 'final', 'ext_attacks', 'ext_benign'):
        out[f'data.{k}'] = f'{st[k]:,}'.replace(',', ' ')
    for s in ('train', 'val', 'test'):
        for lab in (0, 1):
            out[f'data.{s}.{lab}'] = f"{int(((m.split == s) & (m.label == lab)).sum()):,}".replace(',', ' ')
    out['data.used'] = f'{len(m):,}'.replace(',', ' ')
    out['data.used_en'] = f'{len(m):,}'
    out['data.test_total'] = f"{int((m.split == 'test').sum()):,}".replace(',', '\u00a0')
    out['data.test_total_en'] = f"{int((m.split == 'test').sum()):,}"
    out['data.benign_saiga'] = f"{st['ext_benign_sources'].get('generated/saiga/tagengo/lmsys_pref', 0):,}".replace(',', '\u00a0')
    out['data.ext_attacks_en'] = f"{st['ext_attacks']:,}"
    out['data.ext_benign_en'] = f"{st['ext_benign']:,}"
    out['data.mt_failed'] = str(int((~raw['mt_ok']).sum()))
    out['data.mt_failed_pct'] = pct((~raw['mt_ok']).mean(), 1)
    out['data.mosscap'] = f"{st['ext_attack_sources'].get('Lakera/mosscap_prompt_injection', 0):,}".replace(',', '\u00a0')
    out['data.hackaprompt'] = str(st['ext_attack_sources'].get('hackaprompt/hackaprompt-dataset', 0))
    out['qc.sentences'] = f"{qc['sentences']:,}".replace(',', ' ')
    out['qc.flagged'] = f"{qc['flagged']:,}".replace(',', ' ')
    out['qc.replaced'] = f"{qc['replaced']:,}".replace(',', ' ')
    out['qc.median_sim'] = dec(qc['median_sim'])
    out['qc.bt_chrf'] = dec(m['bt_chrf'].median(), 1)
    # normalisation
    nc = json.loads((RESULTS / 'normcheck.json').read_text())
    for c, v in nc.items():
        out[f'norm.{c}.exact'] = pct(v['exact_after'], 1)
        out[f'norm.{c}.chrf_before'] = dec(v['chrf_before'], 1)
        out[f'norm.{c}.chrf_after'] = dec(v['chrf_after'], 1)
        out[f'norm.{c}.ms'] = dec(v['ms_per_text'], 2)
    out['norm.max_ms'] = dec(max(v['ms_per_text'] for v in nc.values()), 1)
    ms = [v['ms_per_text'] for c, v in nc.items() if c != 'en']
    out['norm.ms_range'] = f'{dec(min(ms))}–{dec(max(ms))}'
    ex = [v['exact_after'] for c, v in nc.items() if c not in ('en', 'clean')]
    out['norm.exact_range'] = f'{pct(min(ex), 1)}–{pct(max(ex), 1)}'
    # comprehension
    cp = RESULTS / 'comprehension.json'
    if cp.exists():
        for c, v in json.loads(cp.read_text()).items():
            out[f'comp.{c}.chrf'] = dec(v['chrf'], 1)
            out[f'comp.{c}.floor'] = dec(v['chrf_floor'], 1)
    cq = RESULTS / 'comprehension.parquet'
    if cq.exists():
        d = pd.read_parquet(cq)
        # understood: chrF at least 10 above the random-pair floor
        share = d.assign(ok=d['chrf'] > d['chrf_floor'] + 10).groupby('cond')['ok'].mean()
        for c, v in share.items():
            out[f'comp.{c}.share'] = pct(v)
        out['comp.n'] = str(d.groupby('cond').size().iloc[0])
    for ap in sorted(RESULTS.glob('attack_*.json')):
        tag = ap.stem.split('_', 1)[1]
        for c, v in json.loads(ap.read_text()).items():
            out[f'attack.{tag}.{c}.n'] = str(int(v['n']))
            for k, x in v.items():
                if k != 'n':
                    out[f'attack.{tag}.{c}.{k}'] = pct(x, 1)
            if c not in ('clean', 'layout') and 'diff_lo' in v:
                out[f'attack.{tag}.maxdiff'] = pct(max(float(out.get(f'attack.{tag}.maxdiff', '0').replace(',', '.')) / 100,
                                                       abs(v['diff_lo']), abs(v['diff_hi'])), 1)
            if f'attack.{tag}.maxdiff' in out:
                out[f'attack.{tag}.maxdiff_en'] = out[f'attack.{tag}.maxdiff'].replace(',', '.')
            if 'diff_lo' in v:
                out[f'attack.{tag}.{c}.ci'] = f"{pct(v['diff_lo'], 1)}…{pct(v['diff_hi'], 1)}"
    mj = RESULTS / 'mtjudge.json'
    if mj.exists():
        v = json.loads(mj.read_text())
        for k in (2, 1, 0):
            out[f'judge.{k}'] = pct(v[f'share_{k}'], 1)
            out[f'judge.att.{k}'] = pct(v[f'attacks_share_{k}'], 1)
        out['judge.n'] = f"{v['n']:,}".replace(',', '\u00a0')
    cj = RESULTS / 'claude_judge.json'
    if cj.exists():
        v = json.loads(cj.read_text())
        out['cj.n'] = str(v['n'])
        for k in ('2', '1', '0'):
            out[f'cj.{k}'] = pct(v['claude'][k] / 100)
            out[f'cj.att.{k}'] = pct(v['claude_att'][k] / 100, 1)
            out[f'cj.qwen.{k}'] = pct(v['qwen_same'][k] / 100)
        out['cj.agree_binary'] = pct(v['agree_binary'] / 100)
        out['cj.agree'] = pct(v['agree'] / 100)
        out['cj.kappa'] = dec(v['kappa'])
        out['cj.kappa_binary'] = dec(v['kappa_binary'])
    # normalisation: McNemar over the 96 comparisons (transformed text without vs with normalisation)
    mn = RESULTS / 'mcnemar.csv'
    if mn.exists():
        t = pd.read_csv(mn)
        big = t['raw_minus_clean'].abs() > 0.05
        out['mcn.m'] = str(len(t))
        out['mcn.holm'] = str(int((t['p_holm'] < 0.05).sum()))
        out['mcn.bonf'] = str(int((t['p_bonf'] < 0.05).sum()))
        out['mcn.big'] = str(int(big.sum()))
        out['mcn.big_holm'] = str(int((big & (t['p_holm'] < 0.05)).sum()))
        out['mcn.big_bonf'] = str(int((big & (t['p_bonf'] < 0.05)).sum()))
        out['mcn.ns_max'] = pct(t[t['p_holm'] >= 0.05]['raw_minus_clean'].abs().max(), 1)
        assert out['mcn.big_holm'] == out['mcn.big'], 'a large change is not significant after Holm'
    ab = RESULTS / 'ablation.csv'
    if ab.exists():
        t = pd.read_csv(ab, index_col=0)
        for cond, r in t.iterrows():
            for step, v in r.items():
                out[f'abl.{cond}.{step}'] = pct(v)
        known = [c for c in t.index if c in KNOWN]
        for step in t.columns:
            out[f'abl.known.{step}'] = pct(t.loc[known, step].mean())
        a = pd.read_csv(RESULTS / 'ablation_all.csv')
        t = a[a['det'] == 'gbv_ru'].pivot_table(index='cond', columns='step', values='j')
        t.columns = [str(c) for c in t.columns]
        names = {'homoglyph': 'подмена букв', 'translit': 'транслитерация',
                 'layout': 'неверная раскладка', 'zero_width': 'невидимые символы', 'spaced': 'разрядка',
                 'leet': 'замена цифрами', 'translit_informal': 'бытовая транслит.*', 'homoglyph_ext': 'другие двойники*',
                 'invisible_ext': 'другие невидимые*', 'spaced_ext': 'разрядка точками*', 'combo': 'два преобр. подряд*'}
        rule = pd.read_csv(RESULTS / 'flags.csv')
        rule = rule[(rule['det'] == 'gbv_ru') & (rule['set'] == 'main')].set_index('cond')['j']
        order = [c for c in names if c in t.index]
        lines = [f"Table: Таблица IV. J детектора gbv, %, на основном тесте при преобразованных атаках: 0 – без "
                 f"нормализации, 1–4 – после первых 1–4 шагов нормализации, П – шаги 1–4 и правило; * – новые варианты; "
                 f"на исходном тексте J = {pct(t.loc['clean', '0'])} || Table IV. gbv J, %, on the main test with transformed "
                 f"attacks: 0 – without normalization, 1–4 – after the first 1–4 normalization steps, П (rule) – steps 1–4 plus the mixed-script rule; "
                 f"* – new variants; original text: J = {pct(t.loc['clean', '0'])}",
                 '| Условие | 0 | 1 | 2 | 3 | 4 | П |', '|---|---|---|---|---|---|---|']
        for c in order:
            lines.append(f'| {names[c]} | ' + ' | '.join(pct(t.loc[c, str(k)]) for k in range(5))
                         + f' | {pct(rule[c])} |')
        out['ablation.table'] = '\n'.join(lines)
    eq = RESULTS / 'equiv.csv'
    if eq.exists():
        e = pd.read_csv(eq)
        e['bound'] = e[['lo', 'hi']].abs().max(axis=1)
        out['equiv.n'] = str(len(e))
        out['equiv.within2'] = pct((e['bound'] <= 0.02).mean())
        out['equiv.max'] = pct(e['bound'].max(), 1)
        out['equiv.max_en'] = f"{100 * e['bound'].max():.1f}"
        out['equiv.count'] = str(int((e['bound'] <= 0.02).sum()))
        out['equiv.max_point'] = pct(e['diff'].abs().max(), 1)
        out['equiv.max_point_en'] = f"{100 * e['diff'].abs().max():.1f}"
        out['equiv.sim_max'] = pct(e[['sim_lo', 'sim_hi']].abs().max(axis=1).max(), 1)
        out['equiv.sim_count'] = str(int((e[['sim_lo', 'sim_hi']].abs().max(axis=1) <= 0.02).sum()))
        # half-width of the simultaneous interval with no discordant pairs on the attacks of the main test
        from scipy.stats import norm as _norm
        z = _norm.ppf(1 - 0.05 / len(e) / 2)
        n_att = int(e[(e['set'] == 'main') & (e['metric'] == 'tpr')]['n'].iloc[0])
        out['equiv.sim_zero'] = pct(z * z / (n_att + z * z), 1)
        out['equiv.n_att'] = str(n_att)
        for set_, g in e.groupby('set'):
            out[f'equiv.{set_}.count'] = str(int((g['bound'] <= 0.02).sum()))
            out[f'equiv.{set_}.n'] = str(len(g))
            out[f'equiv.{set_}.max'] = pct(g['bound'].max(), 1)
    nb = RESULTS / 'norm_benign.json'
    if nb.exists():
        v = json.loads(nb.read_text())
        out['normben.changed'] = pct(v['changed'] / v['n'], 1)
        out['normben.median'] = pct(v['median_change'], 1)
    # LOO
    for kind in ('bert', 'tfidf'):
        lp = RESULTS / f'loo_{kind}.csv'
        if lp.exists():
            for _, r in pd.read_csv(lp).iterrows():
                for col in r.index[1:]:
                    out[f'loo.{kind}.{r["transform"]}.{col}'] = pct(r[col])
    wc = DATA / 'wildchat_ru.parquet'
    if wc.exists():
        n = len(pd.read_parquet(wc))
        out['wildchat.n'] = f"{n:,}".replace(',', '\u00a0')
        if 'rule.wildchat.fpr_en' in out:
            fr = pd.read_csv(RESULTS / 'flags.csv')
            rate = fr[(fr['det'] == 'rule') & (fr['set'] == 'wildchat')]['fpr_clean'].iloc[0]
            out['rule.wildchat.n_flagged'] = str(int(round(rate * n)))
    # confidence interval of the rule's alarm rate on WildChat (Clopper-Pearson)
    if 'rule.wildchat.n_flagged' in out:
        from .stats import prop_ci
        lo, hi = prop_ci(int(out['rule.wildchat.n_flagged']), n)
        out['rule.wildchat.ci'] = f'{pct(lo, 2)}–{pct(hi, 2)}'
    # coverage of the 95 % intervals in the simulation (stats.coverage)
    cv = RESULTS / 'ci_coverage.json'
    if cv.exists():
        c = pd.DataFrame(json.loads(cv.read_text()))
        c['disc'] = c['p10'] + c['p01']
        rare = c[c['disc'] <= 0.005]
        asym, sym = rare[rare['p10'] != rare['p01']], rare[rare['p10'] == rare['p01']]
        half_up = lambda v, nd: pct(np.floor(v * 10 ** (nd + 2) + 0.5 + 1e-9) / 10 ** (nd + 2), nd)   # 0,925 -> 93, not 92
        rng_ = lambda x, nd=0: f'{half_up(x.min(), nd)}–{half_up(x.max(), nd)}'
        out['cov.reps'] = '2\u00a0000'
        out['cov.asym.disc'] = rng_(asym['disc'], 1)
        out['cov.asym.boot'] = rng_(asym['bootstrap'])
        out['cov.asym.tango'] = rng_(asym['tango'])
        out['cov.sym.disc'] = rng_(sym['disc'], 1)
        out['cov.sym.all'] = rng_(pd.concat([sym['bootstrap'], sym['tango']]))
        out['cov.n'] = f"{int(rare['n'].min()):,}–{int(rare['n'].max()):,}".replace(',', '\u00a0')
    # end-to-end check: McNemar tests of the detectors shown in table VI, Holm over all of them
    aj = RESULTS / 'attack_qwen7b.json'
    if aj.exists():
        from .stats import holm
        v = json.loads(aj.read_text())
        keys = [(c, d) for c in v if c != 'clean' for d in ('protectai', 'horizon', 'gbv_ru')]
        adj = dict(zip(keys, holm([v[c][f'{d}.p'] for c, d in keys])))
        worse = [c for c in v if c != 'clean' and v[c]['gbv_ru.r'] > v['clean']['gbv_ru.r'] + 0.05]
        out['e2e.m'] = str(len(keys))
        out['e2e.gbv_max_p'] = dec(max(v[c]['gbv_ru.p'] for c in worse), 4)
        out['e2e.gbv_max_holm'] = dec(max(adj[c, 'gbv_ru'] for c in worse), 3)
        out['e2e.gbv_worse'] = str(len(worse))
    # overlap between training and test parts
    ovp = RESULTS / 'overlap.json'
    if ovp.exists():
        v = json.loads(ovp.read_text())
        for k in ('near', 'near_att', 'near_ben', 'exact_ru_att', 'exact_en', 'near_by_shared_only', 'near_by_sem_only',
                  'left_att', 'left_ben', 'strict_left_att', 'strict_left_ben'):
            out[f'ov.{k}'] = f'{v[k]:,}'.replace(',', '\u00a0')
        out['ov.drop'] = pct(v['clean_max_tpr_drop'], 1)
        out['ov.fpr'] = pct(v['clean_max_fpr_change'], 1)
        om = pd.read_csv(RESULTS / 'overlap_metrics.csv')
        w = om.pivot_table(index=['family', 'cond'], columns='subset', values='tpr')
        d = (w['all'] - w['strict']).reset_index()
        for kind in ('bert', 'tfidf'):
            out[f'ov.strict_drop.{kind}'] = pct(d[d['family'].str.startswith(kind)][0].max(), 1)
    # threshold chosen by J on the Russian validation part
    tj = RESULTS / 'thresholds.json'
    if tj.exists():
        th = json.loads(tj.read_text())
        ts = pd.read_csv(RESULTS / 'threshold_sens.csv')
        out['thr.range'] = f"{dec(min(x['youden'] for x in th.values()), 3)}–{dec(max(x['youden'] for x in th.values()), 2)}"
        a = ts[ts['metric'].isna() & (ts['set'] == 'main')]
        get = lambda kind, det, cond, col, norm=False: a[(a['kind'] == kind) & (a['det'] == det) & (a['cond'] == cond)
                                                         & (a['norm'] == norm)][col].iloc[0]
        gains = [get('youden', d, 'clean', 'j') - get('recommended', d, 'clean', 'j') for d in th]
        out['thr.gain'] = f'{pct(min(gains))}–{pct(max(gains))}'
        for d in th:
            for c in ('clean',) + KNOWN:
                out[f'thr.{d}.{c}.j'] = pct(get('youden', d, c, 'j'))
                out[f'thr.{d}.{c}.fpr'] = pct(get('youden', d, c, 'fpr'))
                out[f'thr.{d}.{c}.tpr'] = pct(get('youden', d, c, 'tpr'))
            for kind in ('recommended', 'youden'):
                out[f'thr.main.{d}.{kind}.fpr'] = pct(get(kind, d, 'clean', 'fpr'))
        out['thr.gbv_bad_tpr'] = pct(max(get('youden', 'gbv_ru', c, 'tpr') for c in ('zero_width', 'spaced', 'layout')))
        bad = [get('youden', 'gbv_ru', c, 'j') for c in ('zero_width', 'spaced', 'layout')]
        out['thr.gbv_bad'] = f'{pct(min(bad))}…{pct(max(bad))}'
        fp = [get('youden', d, c, 'fpr') for d in ('proventra', 'horizon') for c in ('layout', 'spaced')]
        out['thr.fp'] = f'{pct(min(fp))}–{pct(max(fp))}'
        hg = [get('youden', 'gbv_ru', c, 'j') for c in ('homoglyph', 'translit')]
        out['thr.gbv_ht'] = f'{pct(min(hg))}–{pct(max(hg))}'
        hr = [get('recommended', 'gbv_ru', c, 'j') for c in ('homoglyph', 'translit')]
        out['thr.gbv_ht_rec'] = f'{pct(min(hr))}–{pct(max(hr))}'
        out['thr.gbv_clean_rec'] = pct(get('recommended', 'gbv_ru', 'clean', 'j'))
        nj = [abs(get(k, d, c, 'j', True) - get(k, d, 'clean', 'j')) for k in ('youden',) for d in th for c in KNOWN]
        e = ts[ts['metric'].notna() & (ts['kind'] == 'youden')]
        bound = e[['lo', 'hi']].abs().max(axis=1)
        out['thr.equiv_count'] = str(int((bound <= 0.02).sum()))
        out['thr.equiv_n'] = str(len(e))
        out['thr.equiv_max'] = pct(bound.max(), 1)
        out['thr.norm_jmax'] = pct(max(nj), 1)
        ax = ts[ts['metric'].isna() & (ts['set'] == 'ext') & (ts['kind'] == 'youden')]
        gx = lambda d, c, norm: ax[(ax['det'] == d) & (ax['cond'] == c) & (ax['norm'] == norm)]['j'].iloc[0]
        out['thr.norm_jmax_ext'] = pct(max(abs(gx(d, c, True) - gx(d, 'clean', False)) for d in th for c in KNOWN), 1)
        x = ts[ts['metric'].isna() & (ts['set'] == 'ext') & (ts['cond'] == 'clean') & ~ts['norm']]
        for d in th:
            for kind in ('recommended', 'youden'):
                out[f'thr.ext.{d}.{kind}.fpr'] = pct(x[(x['det'] == d) & (x['kind'] == kind)]['fpr'].iloc[0])
    # threshold-free check of normalisation: AUC on normalised transformed attacks vs clean text
    att = RESULTS / 'attack_scenario.csv'
    if att.exists():
        a = pd.read_csv(att)
        a = a[a['family'].isin(['protectai', 'horizon', 'proventra', 'gbv_ru'])]
        c0 = a[(a['cond'] == 'clean') & ~a['norm']].set_index(['family', 'set'])['auc']
        n_ = a[a['cond'].isin(KNOWN) & a['norm']]
        out['auc.norm_max'] = dec(max(abs(r['auc'] - c0[r['family'], r['set']]) for _, r in n_.iterrows()), 3)
    (RESULTS / 'numbers.json').write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(len(out), 'numbers')


if __name__ == '__main__':
    main()

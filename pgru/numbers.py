"""Numbers quoted in the article, written to results/numbers.json."""
import json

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
    att = RESULTS / 'attack_scenario.csv'
    if att.exists():
        a = pd.read_csv(att)
        names = {c: T.TITLES_RU[c].replace(' латиницей', '') for c in ('clean',) + KNOWN}
        dets = ('protectai', 'horizon', 'proventra', 'gbv_ru')
        lines = ['Table: Таблица III. J детекторов, %, на основном тесте / внешней выборке после нормализации '
                 '(для исходного текста без неё) при преобразованных атаках',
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
    # McNemar on attacks where TPR dropped by more than 5 points
    mn = RESULTS / 'mcnemar.json'
    if mn.exists():
        t = json.loads(mn.read_text())
        ps = []
        for fam in ('protectai', 'horizon', 'proventra', 'gbv_ru'):
            for s_ in ('main', 'ext'):
                g = f[(f['family'] == fam) & (f['set'] == s_) & ~f['norm']].set_index('cond')['tpr']
                for c in KNOWN:
                    if g['clean'] - g[c] > 0.05:
                        ps.append(t[f'{fam}|{s_}|{c}']['p'])
        out['mcnemar.n'] = str(len(ps))
        # same on benign texts where FPR rose by more than 5 points
        from scipy.stats import binomtest

        from .detectors import THRESHOLDS
        from .metrics import THRESHOLD
        pb = []
        for fam in ('protectai', 'horizon', 'proventra', 'gbv_ru'):
            sc = pd.read_parquet(RESULTS / 'scores' / f'{fam}.parquet')
            th = THRESHOLDS.get(fam, THRESHOLD)
            for s_ in ('main', 'ext'):
                g = f[(f['family'] == fam) & (f['set'] == s_) & ~f['norm']].set_index('cond')['fpr']
                for c in KNOWN:
                    if g[c] - g['clean'] > 0.05:
                        x = sc[(sc['set'] == s_) & (sc['cond'] == c) & (sc['label'] == 0)]
                        a = x[~x['norm']].set_index('row')['score'] >= th
                        b = x[x['norm']].set_index('row')['score'] >= th
                        lost, gained = int((a & ~b).sum()), int((~a & b).sum())
                        pb.append(binomtest(gained, gained + lost, 0.5).pvalue)
        out['mcnemar_benign.n'] = str(len(pb))
        # report as p < bound
        out['mcnemar.max_p'] = next((b for v, b in ((1e-4, '0,0001'), (1e-3, '0,001'), (1e-2, '0,01'), (5e-2, '0,05'))
                                     if max(ps + pb) < v), '1') if ps else '–'
        # all tests survive Bonferroni correction?
        out['mcnemar.bonf'] = 'да' if max(ps + pb) < 0.05 / len(ps + pb) else 'нет'
        print('mcnemar max p', max(ps + pb), 'tests', len(ps + pb))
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
                 f"нормализации, 1–4 – после шагов нормализации 1–4, П – шаги 1–4 и правило; * – новые варианты; "
                 f"на исходном тексте J = {pct(t.loc['clean', '0'])}",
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
            out['rule.wildchat.n_flagged'] = str(round(float(out['rule.wildchat.fpr_en']) / 100 * n))
    (RESULTS / 'numbers.json').write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(len(out), 'numbers')


if __name__ == '__main__':
    main()

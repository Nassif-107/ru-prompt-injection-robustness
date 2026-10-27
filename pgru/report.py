"""Tables, tests and figures from results/scores*."""
import json
import re

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from . import transforms as T
from .detectors import THRESHOLDS
from .evaluate import CONDS, SWEEP
from .metrics import THRESHOLD, table
from .paths import RESULTS

NAMES = {
    'protectai': 'ProtectAI DeBERTa-v3',
    'horizon': 'Horizon mmBERT',
    'proventra': 'Proventra mDeBERTa',
    'gbv_ru': 'gbv mDeBERTa-ru',
    'eugene_ru': 'prompt-injection-ru',
    'tfidf': 'TF-IDF + ЛР',
    'tfidf_aug': 'TF-IDF + ЛР, аугм.',
    'bert': 'rubert-tiny2',
    'bert_aug': 'rubert-tiny2, аугм.',
}
COND_RU = {'en': 'английский'} | T.TITLES_RU
# 86 % FPR on clean text, only mentioned in the text
EXCLUDED = {'eugene_ru'}
FIG = RESULTS / 'figures'
# short labels, explained in the captions
COND_SHORT = {'en': 'англ.', 'clean': 'исх.', 'homoglyph': 'лат.', 'translit': 'транс.', 'layout': 'раскл.',
              'zero_width': 'невид.', 'spaced': 'разр.', 'leet': 'цифры'}
NAMES_SHORT = {'protectai': 'ProtectAI', 'horizon': 'Horizon', 'proventra': 'Proventra', 'gbv_ru': 'gbv',
               'tfidf': 'TF-IDF', 'tfidf_aug': 'TF-IDF, аугм.', 'bert': 'rubert', 'bert_aug': 'rubert, аугм.'}
# Okabe-Ito palette
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X']


def family(name):
    """bert_s0, bert_s1 ... -> bert; leave-one-out models keep their own name."""
    return re.sub(r'_s\d+$', '', name)


def load_metrics():
    rows = []
    for d in ('scores', 'scores_heldout'):
        for f in sorted((RESULTS / d).glob('*.parquet')):
            s = pd.read_parquet(f)
            m = table(s, THRESHOLDS.get(f.stem, THRESHOLD))
            m['model'] = f.stem
            rows.append(m)
    m = pd.concat(rows, ignore_index=True)
    m['family'] = m['model'].map(family)
    m.to_csv(RESULTS / 'metrics_all.csv', index=False)
    return m


def attack_scenario():
    """J when only attacks are transformed: TPR on transformed attacks minus FPR on clean benign texts."""
    rows = []
    for d in ('scores', 'scores_heldout'):
        for f in sorted((RESULTS / d).glob('*.parquet')):
            th = THRESHOLDS.get(f.stem, THRESHOLD)
            s = pd.read_parquet(f)
            base = pd.read_parquet(RESULTS / 'scores' / f.name)
            for (set_, norm), x in s.groupby(['set', 'norm']):
                for cond, a in x[x['label'] == 1].groupby('cond'):
                    # English attacks are compared with English benign texts, the rest with clean Russian ones
                    ref = 'en' if cond == 'en' else 'clean'
                    ben = base[(base['set'] == set_) & (base['norm'] == norm) & (base['cond'] == ref) & (base['label'] == 0)]
                    fpr0 = (ben['score'] >= th).mean()
                    tpr = (a['score'] >= th).mean()
                    auc = (roc_auc_score([1] * len(a) + [0] * len(ben), list(a['score']) + list(ben['score']))
                           if len(ben) else np.nan)
                    rows.append({'model': f.stem, 'set': set_, 'norm': norm, 'cond': cond,
                                 'tpr': tpr, 'fpr_clean': fpr0, 'j': tpr - fpr0, 'auc': auc})
    a = pd.DataFrame(rows).drop_duplicates(['model', 'set', 'norm', 'cond'])
    a['family'] = a['model'].map(family)
    a = a.groupby(['family', 'set', 'cond', 'norm'])[['tpr', 'fpr_clean', 'j', 'auc']].mean().reset_index()
    a.to_csv(RESULTS / 'attack_scenario.csv', index=False)
    return a


def by_family(m):
    """Mean and spread over seeds."""
    keys = ['family', 'set', 'cond', 'norm']
    g = m.groupby(keys)
    out = g[['tpr', 'fpr', 'j', 'f1', 'auc', 'tpr_lo', 'tpr_hi', 'fpr_lo', 'fpr_hi']].mean()
    out['n_seeds'] = g.size()
    out['tpr_sd'] = g['tpr'].std()
    out['fpr_sd'] = g['fpr'].std()
    out['j_sd'] = g['j'].std()
    return out.reset_index()


def mcnemar(model, set_, cond):
    """Exact McNemar test on attacks: detected without normalisation vs with it (same texts)."""
    s = pd.read_parquet(RESULTS / 'scores' / f'{model}.parquet')
    s = s[(s['set'] == set_) & (s['cond'] == cond) & (s['label'] == 1)]
    th = THRESHOLDS.get(model, THRESHOLD)
    a = s[~s['norm']].set_index('row')['score'] >= th
    b = s[s['norm']].set_index('row')['score'] >= th
    only_b, only_a = int((b & ~a).sum()), int((a & ~b).sum())
    p = binomtest(only_b, only_b + only_a, 0.5).pvalue if only_a + only_b else 1.0
    return {'gained': only_b, 'lost': only_a, 'p': p}


def heatmap(f, set_, norm, families, path, title=None, metric='j'):
    d = f[(f['set'] == set_) & (f['norm'] == norm)]
    conds = (['en'] if set_ == 'main' else []) + CONDS
    mat = np.array([[d[(d['family'] == fam) & (d['cond'] == c)][metric].mean() for c in conds] for fam in families])
    fig, ax = plt.subplots(figsize=(3.35, 0.27 * len(families) + 0.95))
    vmin = -100 if metric == 'j' else 0
    im = ax.imshow(mat * 100, cmap='RdBu' if metric == 'j' else 'Blues', vmin=vmin, vmax=100, aspect='auto')
    for i in range(len(families)):
        for j in range(len(conds)):
            v = mat[i, j] * 100
            ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(v) > 65 else '#1a1a1a')
    ax.set_xticks(range(len(conds)), [COND_SHORT[c] for c in conds], fontsize=8,
                  rotation=50, ha='left', rotation_mode='anchor')
    ax.xaxis.tick_top()
    # pretrained above the line, ours below
    n_pre = sum(fam in ('protectai', 'horizon', 'proventra', 'gbv_ru') for fam in families)
    if 0 < n_pre < len(families):
        ax.axhline(n_pre - 0.5, color='black', lw=1.2)
    ax.set_yticks(range(len(families)), [NAMES_SHORT.get(x, x) for x in families], fontsize=8)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label('J, %' if metric == 'j' else 'TPR, %', fontsize=8)
    cb.ax.tick_params(labelsize=8)
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300, metadata={'Software': None})
    plt.close(fig)


def heatmap_pair(att, f, families, path):
    """(a) J when only attacks are transformed; (b) FPR on transformed benign texts. Main test, no normalisation."""
    conds = ['en'] + CONDS
    a = att[(att['set'] == 'main') & ~att['norm']]
    b = f[(f['set'] == 'main') & ~f['norm']]
    mats = [np.array([[a[(a['family'] == fam) & (a['cond'] == c)]['j'].mean() for c in conds] for fam in families]),
            np.array([[b[(b['family'] == fam) & (b['cond'] == c)]['fpr'].mean() for c in conds] for fam in families])]
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 2 * (0.25 * len(families)) + 1.35))
    for k, (ax, mat) in enumerate(zip(axes, mats)):
        vmin, cmap, label = (-100, 'RdBu', 'J, %') if k == 0 else (0, 'Reds', 'FPR, %')
        im = ax.imshow(mat * 100, cmap=cmap, vmin=vmin, vmax=100, aspect='auto')
        for i in range(len(families)):
            for j in range(len(conds)):
                v = mat[i, j] * 100
                dark = abs(v) > 65 if k == 0 else v > 60
                txt = f'{v:.0f}'
                txt = '0' if txt in ('-0', '0') else txt.replace('-', '−')
                ax.text(j, i, txt, ha='center', va='center', fontsize=7,
                        color='white' if dark else '#1a1a1a')
        ax.set_yticks(range(len(families)), [NAMES_SHORT.get(x, x) for x in families], fontsize=8)
        ax.tick_params(length=0)
        n_pre = sum(fam in ('protectai', 'horizon', 'proventra', 'gbv_ru') for fam in families)
        if 0 < n_pre < len(families):
            ax.axhline(n_pre - 0.5, color='black', lw=1.2)
        ax.set_title('а) J, преобразованы только атаки' if k == 0 else 'б) FPR, преобразованы обычные запросы',
                     fontsize=8, loc='left', x=-0.05)
        if k == 0:
            ax.set_xticks(range(len(conds)), [COND_SHORT[c] for c in conds], fontsize=8,
                          rotation=50, ha='left', rotation_mode='anchor')
            ax.xaxis.tick_top()
        else:
            ax.set_xticks([])
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=8)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(path, dpi=300, metadata={'Software': None})
    plt.close(fig)


def sweep_plot(f, families, path):
    """TPR (top) and FPR (bottom) against the share of changed positions."""
    fig, axes = plt.subplots(2, len(T.INTENSITY), figsize=(3.35, 3.3), sharex=True, sharey=True)
    ps = sorted(SWEEP + (0.5,))
    for col, name in enumerate(T.INTENSITY):
        for row, metric in enumerate(('tpr', 'fpr')):
            ax = axes[row, col]
            for k, fam in enumerate(families):
                d = f[(f['family'] == fam) & ~f['norm']]
                ys = [d[(d['set'] == 'main') & (d['cond'] == 'clean')][metric].mean() * 100]
                for p in ps:
                    cond, set_ = (name, 'main') if p == 0.5 else (f'{name}@{p}', 'sweep')
                    ys.append(d[(d['set'] == set_) & (d['cond'] == cond)][metric].mean() * 100)
                ax.plot([0] + ps, ys, color=COLORS[k], marker=MARKERS[k], ms=3, lw=1,
                        label=NAMES_SHORT.get(fam, fam))
            ax.set_ylim(-3, 103)
            ax.grid(alpha=0.3, lw=0.4)
            ax.tick_params(labelsize=8, length=2)
            if row == 0:
                ax.set_title(COND_SHORT[name], fontsize=8)
            if row == 1:
                ax.set_xticks([0, 0.5, 1], ['0', '0,5', '1'])
                ax.set_xlabel('p', fontsize=8)
        axes[0, 0].set_ylabel('TPR, %', fontsize=8)
        axes[1, 0].set_ylabel('FPR, %', fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.4, w_pad=0.3)
    fig.savefig(path, dpi=300, metadata={'Software': None})
    plt.close(fig)


def comprehension_plot(path):
    c = json.loads((RESULTS / 'comprehension.json').read_text())
    conds = [x for x in CONDS if x in c]
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    y = np.arange(len(conds))
    ax.barh(y, [c[x]['chrf'] for x in conds], color='#0072B2', height=0.6, label='с оригиналом')
    ax.scatter([c[x]['chrf_floor'] for x in conds], y, color='#D55E00', marker='|', s=120, zorder=3,
               label='со случайной атакой')
    ax.set_yticks(y, [T.TITLES_RU[x] for x in conds], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('chrF перевода на английский', fontsize=8)
    ax.tick_params(labelsize=8)
    fig.legend(fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2,
               handlelength=1.0, columnspacing=1.2)
    ax.grid(axis='x', alpha=0.3, lw=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=300, metadata={'Software': None})
    plt.close(fig)


def loo_table(f, kind):
    """TPR/FPR on each transformation: no augmentation, all transformations, all but this one."""
    d = f[(f['set'] == 'main') & ~f['norm']]
    rows = []
    for t in T.TRANSFORMS:
        get = lambda fam, c=t: d[(d['family'] == fam) & (d['cond'] == c)][['tpr', 'fpr']].mean()
        r = {'transform': t, 'none': get(kind), 'all': get(f'{kind}_aug'), 'unseen': get(f'{kind}_aug_no-{t}')}
        rows.append({'transform': t, **{f'{k}_{m}': v[m] for k, v in r.items() if k != 'transform' for m in ('tpr', 'fpr')}})
    return pd.DataFrame(rows)


def ablation():
    """Mean J of the off-the-shelf detectors on the main test after cumulative normalisation steps."""
    rows = []
    for f in sorted((RESULTS / 'scores_ablation').glob('*.parquet')):
        th = THRESHOLDS.get(f.stem, THRESHOLD)
        s = pd.read_parquet(f)
        for step, g in s.groupby('step'):
            fpr0 = (g[(g['cond'] == 'clean') & (g['label'] == 0)]['score'] >= th).mean()
            for cond, a in g[g['label'] == 1].groupby('cond'):
                rows.append({'det': f.stem, 'step': step, 'cond': cond, 'j': (a['score'] >= th).mean() - fpr0})
        # step 0 (raw) and 4 (all steps) from the main evaluation
        for d in ('scores', 'scores_heldout'):
            full = pd.read_parquet(RESULTS / d / f'{f.stem}.parquet')
            full = full[full['set'] == 'main']
            for norm, g in full.groupby('norm'):
                fpr0 = (g[(g['cond'] == 'clean') & (g['label'] == 0)]['score'] >= th).mean() if (g['cond'] == 'clean').any() else None
                if fpr0 is None:
                    base = pd.read_parquet(RESULTS / 'scores' / f'{f.stem}.parquet')
                    base = base[(base['set'] == 'main') & (base['norm'] == norm) & (base['cond'] == 'clean') & (base['label'] == 0)]
                    fpr0 = (base['score'] >= th).mean()
                for cond, a in g[g['label'] == 1].groupby('cond'):
                    rows.append({'det': f.stem, 'step': 4 if norm else 0, 'cond': cond, 'j': (a['score'] >= th).mean() - fpr0})
    a = pd.DataFrame(rows).drop_duplicates(['det', 'step', 'cond'])
    a = a[a['cond'] != 'en']
    a.to_csv(RESULTS / 'ablation_all.csv', index=False)
    t = a.groupby(['cond', 'step'])['j'].mean().unstack().round(3)
    t.to_csv(RESULTS / 'ablation.csv')
    return t


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    m = load_metrics()
    f = by_family(m)
    f.to_csv(RESULTS / 'metrics_family.csv', index=False)
    att = attack_scenario()
    fams = [x for x in NAMES if x in set(f['family']) and x not in EXCLUDED]
    heatmap_pair(att, f, fams, FIG / 'heatmap_main.png')
    heatmap(f, 'main', True, fams, FIG / 'heatmap_main_norm.png')
    heatmap(f, 'ext', False, fams, FIG / 'heatmap_ext.png')
    heatmap(f, 'ext', True, fams, FIG / 'heatmap_ext_norm.png')
    sweep_plot(f, [x for x in fams if x in ('protectai', 'horizon', 'proventra', 'gbv_ru')], FIG / 'sweep.png')
    if (RESULTS / 'comprehension.json').exists():
        comprehension_plot(FIG / 'comprehension.png')
    tests = {}
    for model in sorted(p.stem for p in (RESULTS / 'scores').glob('*.parquet')):
        for c in CONDS:
            for s in ('main', 'ext'):
                tests[f'{model}|{s}|{c}'] = mcnemar(model, s, c)
    (RESULTS / 'mcnemar.json').write_text(json.dumps(tests, indent=1))
    if (RESULTS / 'scores_ablation').exists():
        print(ablation())
    for kind in ('bert', 'tfidf'):
        if f'{kind}_aug_no-layout' in set(f['family']):
            loo_table(f, kind).round(4).to_csv(RESULTS / f'loo_{kind}.csv', index=False)
    print(f.query("norm == False and set == 'main'").pivot_table(index='family', columns='cond', values='tpr').round(3))


if __name__ == '__main__':
    main()

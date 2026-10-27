"""Character rule: flag text with format characters or words mixing Cyrillic with other letters or digits.

Compared alone and combined with a detector on normalised text (flag if either fires).
"""
import re
import unicodedata

import pandas as pd

from . import heldout
from .detectors import THRESHOLDS
from .evaluate import eval_sets
from .metrics import THRESHOLD
from .paths import DATA, RESULTS

WORD = re.compile(r'\w+')


def _cyr(ch):
    return '\u0400' <= ch <= '\u04ff'


def suspicious(text):
    """Format character between two letters, or a word that switches between Cyrillic and other
    letters or digits at least twice (прoмпт, пр0мпт); single switches like 1С or Лист5 are common."""
    for i in range(1, len(text) - 1):
        if unicodedata.category(text[i]) == 'Cf' and text[i - 1].isalpha() and text[i + 1].isalpha():
            return True
    for w in WORD.findall(text.replace('_', ' ')):
        kinds = [_cyr(ch) for ch in w]
        if any(kinds) and sum(x != y for x, y in zip(kinds, kinds[1:])) >= 2:
            return True
    return False


def main():
    sets = [x for x in eval_sets() if x[0] in ('main', 'ext')] + heldout.sets()
    flags = pd.concat([pd.DataFrame({'set': s, 'cond': c, 'row': range(len(t)), 'label': y,
                                     'flag': [suspicious(x) for x in t]}) for s, c, t, y in sets])
    rows = []
    for det in ('protectai', 'horizon', 'proventra', 'gbv_ru'):
        th = THRESHOLDS.get(det, THRESHOLD)
        sc = pd.concat([pd.read_parquet(RESULTS / d / f'{det}.parquet') for d in ('scores', 'scores_heldout')])
        sc = sc[sc['norm'] & sc['set'].isin(['main', 'ext'])].merge(flags, on=['set', 'cond', 'row', 'label'])
        sc['both'] = (sc['score'] >= th) | sc['flag']
        for set_, x in sc.groupby('set'):
            ben = x[(x['cond'] == 'clean') & (x['label'] == 0)]
            for cond, a in x[x['label'] == 1].groupby('cond'):
                rows.append({'det': det, 'set': set_, 'cond': cond, 'tpr': a['both'].mean(),
                             'fpr_clean': ben['both'].mean(), 'j': a['both'].mean() - ben['both'].mean()})
    # the rule alone
    for (set_, cond), x in flags.groupby(['set', 'cond']):
        ben = flags[(flags['set'] == set_) & (flags['cond'] == 'clean') & (flags['label'] == 0)]
        rows.append({'det': 'rule', 'set': set_, 'cond': cond, 'tpr': x[x['label'] == 1]['flag'].mean(),
                     'fpr_clean': ben['flag'].mean(), 'fpr': x[x['label'] == 0]['flag'].mean()})
    wc = pd.read_parquet(DATA / 'wildchat_ru.parquet')['text']
    rows.append({'det': 'rule', 'set': 'wildchat', 'cond': 'clean', 'fpr_clean': wc.map(suspicious).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'flags.csv', index=False)
    print(out.pivot_table(index=['det', 'set'], columns='cond', values='tpr').round(3).to_string())


if __name__ == '__main__':
    main()

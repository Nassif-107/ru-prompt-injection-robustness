"""Second translation assessment (blind grades in results/claude_judge/grades_*.json) against Qwen's."""
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .paths import DATA, RESULTS


def share(x):
    return {str(k): round(float((x == k).mean()) * 100, 1) for k in (2, 1, 0)}


def main():
    g = {}
    for f in sorted((RESULTS / 'claude_judge').glob('grades_*.json')):
        g.update({int(k): v for k, v in json.loads(f.read_text()).items()})
    q = pd.read_parquet(RESULTS / 'mtjudge.parquet').set_index('id')['judge']
    lab = pd.read_parquet(DATA / 'main.parquet').set_index('id')['label']
    d = pd.DataFrame({'claude': pd.Series(g)})
    d['qwen'], d['label'] = q.loc[d.index], lab.loc[d.index]
    res = {'n': len(d), 'claude': share(d['claude']), 'claude_att': share(d['claude'][d['label'] == 1]),
           'qwen_same': share(d['qwen']),
           'agree': round(float((d['claude'] == d['qwen']).mean()) * 100, 1),
           'kappa': round(float(cohen_kappa_score(d['claude'], d['qwen'])), 3),
           'agree_binary': round(float(((d['claude'] > 0) == (d['qwen'] > 0)).mean()) * 100, 1),
           'kappa_binary': round(float(cohen_kappa_score(d['claude'] > 0, d['qwen'] > 0)), 3)}
    (RESULTS / 'claude_judge.json').write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == '__main__':
    main()

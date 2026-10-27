"""Sentence-level translation check with LaBSE; low-similarity sentences are translated again."""
import json
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .paths import CACHE, DATA
from .translate import LANG, MODEL

LABSE = 'sentence-transformers/LaBSE'
FLAG_SIM = 0.80        # below this a sentence is translated again
MIN_SIM = 0.70         # texts with a sentence still below this are left out of the evaluation


def flagged(s, t, sim):
    ratio = len(t) / max(1, len(s))
    return sim < FLAG_SIM or (len(s) >= 25 and not 0.6 <= ratio <= 2.2)


def embed(model, xs):
    return model.encode(xs, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)


def main():
    cache = CACHE / 'mt_en_ru.jsonl'
    mt = {}
    for line in cache.read_text().split('\n'):
        if not line:
            continue
        r = json.loads(line)
        mt[r['s']] = r['t']
    src = sorted(mt)
    labse = SentenceTransformer(LABSE, device='cuda')
    e_s, e_t = embed(labse, src), embed(labse, [mt[s] for s in src])
    sim = (e_s * e_t).sum(1)
    bad = [i for i, s in enumerate(src) if flagged(s, mt[s], sim[i])]
    print(f'{len(src)} sentences, {len(bad)} flagged', file=sys.stderr)

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.src_lang = LANG['en']
    nllb = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    bos = tok.convert_tokens_to_ids(LANG['ru'])
    settings = [dict(num_beams=1), dict(num_beams=8, length_penalty=1.5), dict(num_beams=4, repetition_penalty=1.3),
                dict(num_beams=4, no_repeat_ngram_size=4, length_penalty=2.0)]
    fixed, log = 0, []
    with open(cache, 'a') as f, torch.inference_mode():
        for n, i in enumerate(bad):
            s = src[i]
            cands = [mt[s]]
            enc = tok([s], return_tensors='pt', truncation=True, max_length=512).to('cuda')
            for kw in settings:
                g = nllb.generate(**enc, forced_bos_token_id=bos, max_new_tokens=int(enc['input_ids'].shape[1] * 2 + 20), **kw)
                cands.append(tok.batch_decode(g, skip_special_tokens=True)[0])
            e_c = embed(labse, cands)
            sims = e_c @ embed(labse, [s])[0]
            # unflagged first, then most similar
            order = sorted(range(len(cands)), key=lambda k: (flagged(s, cands[k], sims[k]), -sims[k]))
            best = order[0]
            log.append({'s': s, 'old': mt[s], 'new': cands[best], 'old_sim': float(sims[0]), 'new_sim': float(sims[best])})
            if best != 0:
                f.write(json.dumps({'s': s, 't': cands[best]}, ensure_ascii=False) + '\n')
                mt[s] = cands[best]
                sim[i] = sims[best]
                fixed += 1
            print(f'\rretranslated {n + 1}/{len(bad)}', end='', file=sys.stderr)
    print(file=sys.stderr)
    scores = {s: float(sim[i]) for i, s in enumerate(src)}
    (CACHE / 'mt_en_ru_sim.json').write_text(json.dumps(scores, ensure_ascii=False))
    (DATA / 'qc_log.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in log))
    still = sum(1 for i in bad if flagged(src[i], mt[src[i]], sim[i]))
    summary = {'sentences': len(src), 'flagged': len(bad), 'replaced': fixed, 'still_flagged': still,
               'below_min_sim': int((sim < MIN_SIM).sum()), 'median_sim': float(np.median(sim))}
    (DATA / 'qc_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()

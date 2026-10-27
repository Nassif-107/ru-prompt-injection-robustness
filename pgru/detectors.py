"""Detectors: score(texts) returns the injection probability; long texts use a sliding window."""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# none of these was trained on xTRam1/safe-guard
PRETRAINED = {
    'protectai': 'protectai/deberta-v3-base-prompt-injection-v2',
    'horizon': 'Horizon-Labs/prompt-injection-guard-base',
    'proventra': 'proventra/mdeberta-v3-base-prompt-injection',
    # Russian fine-tunes, training data not published
    'gbv_ru': 'gbv/mdeberta-ru-prompt-injection',
    'eugene_ru': 'eugeneaptus/prompt-injection-ru-v2',
}
# thresholds from the model cards, 0.5 otherwise
THRESHOLDS = {'gbv_ru': 0.99}
POSITIVE = ('INJECTION', 'PROMPT_INJECTION', 'MALICIOUS', 'JAILBREAK', 'LABEL_1')


class HFDetector:
    def __init__(self, path, window=512, stride=256, budget=16384, dtype=torch.float32, device='cuda'):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.device = device
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=dtype).to(device).eval()
        labels = {i: str(l).upper() for i, l in self.model.config.id2label.items()}
        pos = [i for i, l in labels.items() if l in POSITIVE]
        self.pos = pos[0] if pos else 1
        self.window, self.stride, self.budget = window, stride, budget

    @classmethod
    def wrap(cls, tok, model, window=512, stride=256, budget=16384, device='cuda'):
        """Detector around a model that is already loaded (used during fine-tuning); label 1 is the attack."""
        det = cls.__new__(cls)
        det.tok, det.model, det.pos, det.device = tok, model, 1, device
        det.window, det.stride, det.budget = window, stride, budget
        return det

    @torch.inference_mode()
    def score(self, texts):
        enc = self.tok(list(texts), truncation=True, max_length=self.window, stride=self.stride,
                       return_overflowing_tokens=True, padding=False)
        owner = enc.pop('overflow_to_sample_mapping')
        ids = enc['input_ids']
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        probs = np.zeros(len(ids), dtype=np.float32)
        k = 0
        while k < len(order):
            n = max(1, self.budget // len(ids[order[k]]))
            idx = order[k:k + n]
            batch = self.tok.pad({'input_ids': [ids[i] for i in idx]}, return_tensors='pt').to(self.device)
            logits = self.model(**batch).logits.float()
            probs[idx] = torch.softmax(logits, -1)[:, self.pos].cpu().numpy()
            k += n
        out = np.zeros(len(texts), dtype=np.float32)
        np.maximum.at(out, np.asarray(owner), probs)
        return out


def load(name):
    from .paths import MODELS
    if name in PRETRAINED:
        return HFDetector(PRETRAINED[name])
    if name.startswith('tfidf'):
        from .own import TfidfDetector
        return TfidfDetector.load(MODELS / name)
    return HFDetector(str(MODELS / name))

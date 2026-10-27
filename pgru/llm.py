"""Greedy chat generation: transformers with 4-bit weights, or llama.cpp for GGUF files."""
import os
from pathlib import Path

import torch


class HFChat:
    def __init__(self, name):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = 'left'
        self.model = AutoModelForCausalLM.from_pretrained(
            name, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                         bnb_4bit_compute_dtype=torch.bfloat16),
            device_map='cuda').eval()

    def _gen(self, prompts, max_new):
        try:
            b = self.tok(prompts, return_tensors='pt', padding=True).to('cuda')
            with torch.inference_mode():
                g = self.model.generate(**b, max_new_tokens=max_new, do_sample=False)
            return self.tok.batch_decode(g[:, b['input_ids'].shape[1]:], skip_special_tokens=True)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(prompts) == 1:
                raise
            h = len(prompts) // 2
            return self._gen(prompts[:h], max_new) + self._gen(prompts[h:], max_new)

    def chat(self, conversations, max_new=200, budget=5000):
        """conversations: list of message lists; batches sized by prompt length."""
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
        lens = [len(self.tok(p)['input_ids']) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: -lens[i])
        out, k = [None] * len(prompts), 0
        while k < len(order):
            n = max(1, min(16, budget // (lens[order[k]] + max_new)))
            idx = order[k:k + n]
            for i, a in zip(idx, self._gen([prompts[i] for i in idx], max_new)):
                out[i] = a
            k += n
        return out


class GGUFChat:
    def __init__(self, path, gpu_layers=-1, ctx=4096):
        # CUDA runtime from the pip packages that come with torch
        nv = Path(torch.__file__).parent.parent / 'nvidia'
        os.environ['LD_LIBRARY_PATH'] = f"{nv / 'cuda_runtime' / 'lib'}:{nv / 'cublas' / 'lib'}:" + os.environ.get('LD_LIBRARY_PATH', '')
        import ctypes
        for lib in (nv / 'cuda_runtime' / 'lib' / 'libcudart.so.12', nv / 'cublas' / 'lib' / 'libcublasLt.so.12',
                    nv / 'cublas' / 'lib' / 'libcublas.so.12'):
            ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
        from llama_cpp import Llama
        # smaller compute buffers for long prompts
        self.llm = Llama(model_path=str(path), n_gpu_layers=gpu_layers, n_ctx=ctx, n_batch=256, seed=0, verbose=False)

    def chat(self, conversations, max_new=200, **_):
        out = []
        for c in conversations:
            r = self.llm.create_chat_completion(messages=c, max_tokens=max_new, temperature=0.0, top_k=1)
            out.append(r['choices'][0]['message']['content'] or '')
        return out


def load(spec, gpu_layers=-1):
    """'gguf:<path>' or a Hugging Face model name."""
    if spec.startswith('gguf:'):
        return GGUFChat(spec[5:], gpu_layers=gpu_layers)
    return HFChat(spec)

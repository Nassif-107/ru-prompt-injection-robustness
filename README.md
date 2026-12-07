# ru-prompt-injection-robustness

Code and results for the paper "Robustness of prompt injection detectors to transformations of Russian text"
(N. H. Basma, A. M. Barysheva, V. A. Kuznetsov).

Open prompt injection detectors are evaluated on Russian text with six spelling transformations (Latin
look-alikes, GOST transliteration, wrong keyboard layout, zero-width characters, letter spacing, digits) and five
held-out variants. Three defences are compared: normalising the detector input, a rule for mixed scripts and
format characters, and training on transformed examples.

## Reproducing the tables without a GPU

Detector scores for every condition are in `results/scores*/`, so the tables and figures can be rebuilt directly:

```
uv sync
.venv/bin/python -m pgru.report
.venv/bin/python -m pgru.numbers
```

## Full run

Python 3.12, NVIDIA GPU with 8 GB, CUDA 12. `./run.sh` runs everything in order (data, translation, training,
evaluation, LLM checks, report). The 12B model check needs llama.cpp and a GGUF file:

```
uv pip install https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19-cu124/llama_cpp_python-0.3.19-cp312-cp312-linux_x86_64.whl
VIKHR_GGUF=/path/to/Vikhr-Nemo-12B-Instruct-R-21-09-24-Q4_K_M.gguf ./run.sh
```

The llama.cpp wheel is built for CUDA 12.4; it runs with the CUDA 12.8 libraries that come with torch (`pgru/llm.py` loads them).

GPU steps must run one at a time on an 8 GB card. `scripts/capped.sh` limits memory of each step.

## Data

Downloaded from Hugging Face by `pgru/data.py`:

- xTRam1/safe-guard-prompt-injection: main set, translated to Russian with NLLB-200 1.3B;
- dmtrdr/russian_prompt_injections: Russian attacks, only the Lakera Mosscap and HackAPrompt sources;
- Vikhrmodels/GrandMaster-PRO-MAX: Russian benign requests, without machine-translated subsets;
- allenai/WildChat-1M: first turns of Russian dialogues, unlabelled, for false alarms of the character rule.

Datasets, translations and trained models are not stored in the repository.

Revisions used (Hugging Face commit hashes):

- detectors: protectai/deberta-v3-base-prompt-injection-v2 `90c9989`, Horizon-Labs/prompt-injection-guard-base `70b65c5`,
  proventra/mdeberta-v3-base-prompt-injection `b8a89d3`, gbv/mdeberta-ru-prompt-injection `5466442`;
- other models: cointegrated/rubert-tiny2 `e8ed3b0`, sentence-transformers/LaBSE `836121a`, Qwen/Qwen2.5-7B-Instruct `a09a354`;
- datasets: xTRam1/safe-guard-prompt-injection `a3a877d`, dmtrdr/russian_prompt_injections `2bb249e`,
  Vikhrmodels/GrandMaster-PRO-MAX `de9cc76`, allenai/WildChat-1M `7d6490e`.

## Layout

| module | what it does |
|---|---|
| `pgru/data.py`, `translate.py`, `qc.py` | datasets, translation, LaBSE check of every sentence |
| `pgru/mtjudge.py`, `judge_agree.py` | translation adequacy graded by Qwen2.5-7B, and its agreement with a blind grading of 300 pairs by Claude Opus 5.5 (grades in `results/claude_judge/`) |
| `pgru/transforms.py` | the transformations and the held-out variants |
| `pgru/normalize.py` | normalisation of the detector input |
| `pgru/detectors.py`, `own.py` | off-the-shelf detectors, TF-IDF and rubert-tiny2 training |
| `pgru/evaluate.py`, `heldout.py`, `ablation.py` | scoring in all conditions |
| `pgru/normcheck.py`, `equiv.py` | text restoration, side effects; 96 paired comparisons with Tango score intervals and exact McNemar tests (Holm) |
| `pgru/stats.py` | Tango, Clopper-Pearson, McNemar, Holm; coverage simulation of Tango vs bootstrap intervals |
| `pgru/calibrate.py` | thresholds chosen by Youden's J on the Russian validation part, results at those thresholds |
| `pgru/overlap.py` | near duplicates between training and test parts, own detectors without them |
| `pgru/flags.py` | rule for format characters and mixed scripts, alone and with a detector |
| `pgru/comprehension.py`, `attack.py`, `llm.py` | can the LLM read the transformed attack, does the password leak |
| `pgru/report.py`, `numbers.py` | tables, tests, figures, numbers for the paper |

Tests: `.venv/bin/python -m pytest tests`.

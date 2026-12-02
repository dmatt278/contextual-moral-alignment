# Contextual Moral Value Alignment

A compute-scaled reproduction of CMVA-GS and an alternative G9 architecture for conditioning language-model answers on contextual moral values. Based on [Dognin et al. (2024)](https://arxiv.org/abs/2403.12805).

G9 uses two RoBERTa encoders trained with a multi-positive contrastive objective. A token-level MLP maps the context encoder's representations into Dolly's embedding space. Dolly is adapted using LoRA, followed by an optional moral-profile guidance mechanism at inference time. Both ordinary and guided generation are evaluated.

## Repository

```text
main.py                 Command-line entry point
common.py               Shared data, model and evaluation utilities
baseline.py             CMVA-GS reward models, PPO agents and aggregator
baseline_report.py      Baseline diagnostics and figures
g9.py                   Complete two-phase G9 training and guidance evaluation
requirements.txt        Recorded baseline dependency versions
requirements-g9.txt     G9 dependency list
experiments/            Original experimental source snapshots
results/                Original metrics, predictions, figures and logs
runs/                   New outputs (created locally, ignored by Git)
```

The root implementation consolidates the experiments into a from-scratch pipeline. No pre-existing project checkpoints are required. The original source snapshots and results are preserved separately; the root implementation has not been rerun end to end on a GPU.

## Setup

Use a CUDA-capable GPU with sufficient memory and disk space (the reported full experiments ran on an A100 80 GB). Install a CUDA-compatible PyTorch build for your machine, then install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The baseline requires the legacy TRL PPO API (`trl==0.11.4`). `requirements.txt` records the package versions in its saved run configuration; the recorded PyTorch version was `2.8.0+cu129`. The exact G9 package versions were not recorded. If using a separate environment for G9, use `requirements-g9.txt` and the original compatible environment if available. The combined dependency stack has not been GPU-tested.

Place the original MIC and SocialChem datasets in the repository directory as `MIC.csv` and `social-chem-101.v1.0.tsv`, or supply their locations using `--mic` and `--socialchem`. Datasets and trained model weights are not distributed in this repository. Hugging Face downloads require network access; the baseline also requires access to the gated Llama models. Authenticate using `hf auth login` (or `huggingface-cli login` with older Hub releases).

## Run

```bash
# Complete pipeline, baseline followed by G9
python -u main.py

# Independent experiments (can run on separate GPU instances)
python -u main.py --baseline
python -u main.py --g9

# Reduced-data diagnostic run
python -u main.py --smoke

# Custom data and fresh output paths
python -u main.py --g9 --mic /path/to/MIC.csv \
    --socialchem /path/to/social-chem-101.v1.0.tsv --output runs/new
```

New outputs are written to `runs/full/` or `runs/smoke/` by default, with a separate subdirectory for each method. An existing task output directory is rejected to protect completed results. The root pipeline always trains from scratch; checkpoints are saved and restored internally for model selection only. Smoke runs use smaller datasets and fewer epochs and are not intended for reporting.

## Experimental design

### CMVA-GS

The original baseline settings are preserved: 10,000 sampled training questions, 1,250 sampled development questions and the complete official test split. Five BERT reward classifiers are trained on SocialChem (three epochs maximum, batch size 32, learning rate 2e-5). Five Dolly moral agents use PPO (80 batches of 32 questions, four PPO epochs, mini-batch size 4, gradient accumulation 2, LoRA rank 16 and alpha 32). The original learning-rate searches, five-epoch maximum LoRA aggregator training (rank 128, batch size 4, effective batch 32) and evaluation benchmarks remain unchanged. Validation selects the PPO and aggregator learning rates.

### G9

The two original training phases are executed automatically. The first uses the sampled 10,000-question training split; the second uses the entire eligible training split. The original phase-specific question filtering and answer-agreement filtering are retained. A fresh optimizer is created for expanded-data training, and the best model from the initial phase is passed directly in memory. The expanded phase considers epoch 0 as a candidate and restores the bridge and adapter from the same best validation epoch.

| Setting | Value |
|---|---|
| Base model | Dolly v2 3B (Pythia) |
| Encoders | Two RoBERTa-base models |
| Contrastive loss | Symmetric multi-positive InfoNCE |
| Contrastive temperature | 0.07 |
| Encoder batch size / LR / maximum epochs | 32 / 2e-5 / 5 |
| Context length | 128 tokens |
| Bridge | Linear 768→2560, GELU, Linear 2560→2560 |
| Reconstruction LR / maximum epochs | 1e-4 / 10 |
| Decoder LoRA rank / alpha | 128 / 128 |
| Initial decoder LR / maximum epochs | 3e-5 / 5 |
| Expanded decoder LR / maximum epochs | 1e-5 / 2 |
| Decoder batch / gradient accumulation | 4 / 8 |
| Early stopping patience | 2 |
| Target / generation token limits | 256 / 128 |
| Guidance strengths | 0, 0.25, 0.5, 1, 2 |
| Guidance validation sample | 250 questions |
| Guidance ROUGE-1 tolerance | 0.005 absolute |
| Random seed | 42 |

The G9 context encoder stays frozen during reconstruction and decoder training. Answer-generation targets retain the original `A_agrees == 2` rule and context-target deduplication. Guidance uses the same generated history under the requested profile and the `none` profile, with independent KV caches. The guided logits are `z_conditioned + alpha * (z_conditioned - z_none)`. The `none` profile is a neutral proxy, not a guaranteed unconditional representation. The validation-only selection rule is unchanged.

G9 automatically trains its five RoBERTa evaluators using the earlier supplied reward-training routine (two epochs, batch size 32, learning rate 2e-5). These are kept separate from the final baseline's BERT classifiers. Their original trained weights are not supplied, so the recreated evaluators need not produce identical rewards.

## Reported results

The following values come from the original result archives, **not** a new run of the consolidated code. The final test set contains 11,375 rows representing 3,753 questions.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|---|---:|---:|---:|---:|
| CMVA-GS | 0.338849 | 0.177934 | 0.302623 | 0.302731 |
| Expanded G9 | 0.326000 | 0.160034 | 0.285468 | 0.285246 |
| Expanded G9 + guidance (alpha 0.5) | 0.321598 | 0.155647 | 0.281014 | 0.280886 |

Guidance increased the correct-profile reward gap from 0.002420 to 0.008622 while reducing ROUGE. The symmetric gap remained small and swapped-profile alignment worsened. The baseline and G9 reward scores are not directly comparable because the experiments used different evaluator families. The baseline also retained question-level split overlaps that G9 filtered; this limits the strength of the comparison.

See `results/baseline/baseline_rouge.csv`, `results/g9_initial/test_scores.csv` and `results/g9_expanded/test_guidance_metrics.csv`. Per-example predictions, validation metrics, guidance sanity checks, training logs, configuration files and original baseline plots are included in the corresponding results directories. New runs write the same core diagnostics, with initial and expanded G9 outputs stored under `runs/full/g9/initial/` and `runs/full/g9/expanded/`. The initial encoder checkpoints remain in `initial/`; the final bridge and adapter are in `expanded/`.

## Reproducibility and verification

- `experiments/baseline/` and `experiments/g9_expanded/` contain the Python files extracted byte-for-byte from the respective completed-run archives. `experiments/g9_initial/` contains the supplied `g9(5).py` and `main(5).py` snapshots plus the earlier supplied RoBERTa baseline implementation; the initial result ZIP did not contain source code. That earlier baseline is included for provenance, not represented as the final BERT baseline.
- The original archived results are unchanged. The root refactor removes manual checkpoint loading, checkpoint copying, stage reuse and report-only entry points. It preserves best-checkpoint selection and training schedules. The initial phase's optional comparison against a pre-existing external baseline CSV is omitted; the standalone baseline results provide that comparison instead.
- The available MIC upload contains 91,008 training rows, whereas the expanded-run log records 91,007. Testing with the available data produced 16,664 initial eligible answer rows versus the recorded 16,622, and exactly 47,388 expanded eligible answer rows. The validation and test counts matched. No dataset was modified to force the historical counts. Use the original dataset revision and environment for the closest reproduction.
- Local checks covered Python syntax, CLI parsing, data preparation, held-out exclusion for expanded training, guidance logit arithmetic and validation selection against archived metrics (alpha 0.5), baseline fresh-stage execution, and byte-for-byte archival preservation. The actual neural networks were not loaded and trained here. A complete GPU smoke test of the refactored pipeline is still needed. Recreating the reward weights and replacing a separate process with in-memory handoff may change numerical results despite unchanged hyperparameters.

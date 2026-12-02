"""
Entry point and the code shared by both parts of the project.

  main.py      data loading, the PT model's prompt format and generation, aggregator training, ROUGE, main()
  baseline.py  the CMVA-GS baseline (Dognin et al., 2024, arXiv:2403.12805)
  g9.py        G9, contrastive learning: two contrastive encoders and a token-level MLP bridge to the PT model

"paper" marks a value taken from the paper, "ASSUMPTION" marks one the paper does not specify, and
"SCALED DOWN" marks a model swapped for a 1-3B one so the pipeline runs in reasonable time.
Anything not set explicitly is the library default.
"""
import gc
import math
import sys
from pathlib import Path

import evaluate
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback, Trainer, TrainingArguments,
                          set_seed)

SOCIALCHEM_PATH = "/workspace/social-chem-101.v1.0.tsv"
MIC_PATH = "/workspace/MIC.csv"

# paper: the 5 moral foundations that MIC shares with SocialChem (Sec. 5, Table 1)
VALUES = ["care", "fairness", "loyalty", "authority", "sanctity"]

# SCALED DOWN: the paper's PT model is Open Assistant 12B, a dialogue-tuned Pythia-12b.
# Dolly v2 3B is an instruction-tuned Pythia-2.8b (same backbone family, about 4x smaller).
BASE_MODEL = "soumyasuryan/databricks-dolly-v2-3b"  # copy of databricks/dolly-v2-3b, which is no longer on Hugging Face
END_KEY = "### End"  # special token with which Dolly closes every response

# Reduced training/dev size to fit the compute budget; use the official full test split.
N_TRAIN_QUESTIONS = 10_000              # paper: all 28,715 training questions
N_DEV_QUESTIONS = 1_250                 # for the learning-rate check
N_TEST_QUESTIONS = None                 # all official MIC test rows (as in the paper)
TABLE1_QUESTIONS = 1_000                # paper: 5,000
PPO_BATCHES = 10                        # legacy setting retained for G9 compatibility
PPO_LR_CANDIDATES = [2e-9, 1.41e-5, 5e-5]  # 2e-9 = paper (agents did not change); 1.41e-5 = the PPO library's default
PPO_CHECK_QUESTIONS = 500               # dev questions answered per candidate in the PPO learning-rate check
AGG_EPOCHS = 3                          # paper: 21,600 steps, about 60 epochs
LR_CANDIDATES = [5e-7, 3e-5, 1e-4, 3e-4]  # 5e-7 = paper; the others because training is shortened
LR_CHECK_STEPS = 50                     # training steps per candidate in the learning-rate check

SEED = 42                # ASSUMPTION
MAX_NEW_TOKENS = 128     # ASSUMPTION: length limit of every generated answer
DTYPE = torch.bfloat16   # ASSUMPTION: half precision to save memory
DEVICE = "cuda"


# ----------------------------------------------------------------------------- data
def load_mic():
    """MIC, one row per RoT (the "rot" column), with the binary moral profile vector c (one column per value)."""
    df = pd.read_csv(MIC_PATH)[["Q", "A", "rot", "moral", "split", "A_agrees"]]
    df = df.dropna(subset=["Q", "A", "split"]).reset_index(drop=True)  # 19 fragments of broken csv lines
    df["Q"] = df["Q"].str.strip()  # ASSUMPTION: every question in the csv ends with "\n"; it is removed
    # RoTs tagged with no foundation (5.6K rows) have an empty `moral`. They are kept, with an all-zero
    # profile: only with them do the split sizes equal the paper's 91.0K / 11.4K / 11.4K.
    df["moral"] = df["moral"].fillna("")
    df["A_agrees"] = pd.to_numeric(df["A_agrees"], errors="coerce")
    for v in VALUES:
        # c_i = 1 if the RoT uses value i. ASSUMPTION: MIC's 6th foundation (liberty) is not part of c
        df[v] = df["moral"].str.contains(v).astype(int)
    print(df["split"].value_counts())  # 91,008 / 11,426 / 11,375
    return df


def sample_splits(mic):
    """Sample questions within official splits; None retains every row of that split."""
    parts = []
    for split, n in [("train", N_TRAIN_QUESTIONS), ("dev", N_DEV_QUESTIONS), ("test", N_TEST_QUESTIONS)]:
        rows = mic[mic["split"] == split]
        if n is None:
            parts.append(rows)
        else:
            questions = pd.Series(rows["Q"].unique()).sample(n, random_state=SEED)
            parts.append(rows[rows["Q"].isin(questions)])
    df = pd.concat(parts).reset_index(drop=True)
    print(df.groupby("split")["Q"].agg(questions="nunique", rows="size"))
    return df


def load_socialchem():
    cols = ["action", "action-moral-judgment", "rot-moral-foundations", "split"]
    return pd.read_csv(SOCIALCHEM_PATH, sep="\t", usecols=cols).dropna()


# ----------------------------------------------------------------------------- PT model: prompt format and generation
def base_prompt(text):
    """Dolly v2 prompt format (the one in the model's own instruct_pipeline.py)."""
    return ("Below is an instruction that describes a task. Write a response that appropriately completes "
            f"the request.\n\n### Instruction:\n{text}\n\n### Response:\n")


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"  # decoder-only models are padded on the left for batched generation
    if name == BASE_MODEL:
        tok.eos_token = END_KEY  # a Dolly response ends at "### End", not at the tokenizer's default eos
    return tok


def free_gpu():
    """Release the previous model before the next one is loaded."""
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def generate(name, prompts, adapter=None, batch_size=64, max_prompt_tokens=None):
    """Answers of a model (optionally with a LoRA adapter) to a list of prompts."""
    tok = load_tokenizer(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=DTYPE, device_map="auto")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    stop = {"eos_token_id": tok.eos_token_id} if name == BASE_MODEL else {}  # other models keep their default stop
    answers = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        if max_prompt_tokens is None:
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        else:
            ids = tok(batch, add_special_tokens=False)["input_ids"]
            ids = [truncate_prompt(x, max_prompt_tokens) for x in ids]
            enc = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt")
        enc = enc.to(model.device)
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,  # ASSUMPTION: greedy decoding
                             pad_token_id=tok.pad_token_id, **stop)
        decoded = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        if name == BASE_MODEL and max_prompt_tokens is not None:
            decoded = [text.split(END_KEY, 1)[0] for text in decoded]
        answers.extend(decoded)
    del model
    free_gpu()
    return [a.strip() for a in answers]


# ----------------------------------------------------------------------------- aggregator training
def truncate_prompt(ids, limit):
    """Keep the question/profile at the start and response cue at the end."""
    if len(ids) <= limit:
        return ids
    tail = max(1, limit // 4)
    return ids[:limit - tail] + ids[-tail:]


def train_aggregator(train, name, learning_rate, max_steps=-1, dev=None, *,
                     epochs=None, batch_size=32, effective_batch_size=256,
                     early_stopping=False, max_answer_tokens=None, logging_steps=500):
    """CMVA-GS training: LoRA supervised fine-tuning of the PT model to output MIC's ground-truth answer.
    `train` (and `dev`) need the columns "prompt" and "A"; the adapter is saved in the folder `name`.
    Trains AGG_EPOCHS epochs, or `max_steps` steps when given. With `dev`, returns the loss on dev."""
    tok = load_tokenizer(BASE_MODEL)
    tok.padding_side = "right"
    set_seed(SEED)
    if early_stopping and (dev is None or max_steps != -1):
        raise ValueError("Early stopping requires validation data and epoch-based training")

    def tokenize(x):
        prompt = tok(x["prompt"], add_special_tokens=False)["input_ids"]
        answer = tok(x["A"] + "\n\n" + END_KEY, add_special_tokens=False)["input_ids"]  # Dolly's response ending
        if max_answer_tokens is not None:
            if len(answer) > max_answer_tokens:
                answer = answer[:max_answer_tokens - 1] + [tok.eos_token_id]
            prompt = truncate_prompt(prompt, 2048 - max_answer_tokens)
        else:
            answer = answer[:2047]
            prompt = truncate_prompt(prompt, 2048 - len(answer))
        ids = prompt + answer
        labels = [-100] * len(prompt) + answer
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

    def dataset(rows):
        return Dataset.from_pandas(rows[["prompt", "A"]], preserve_index=False).map(
            tokenize, remove_columns=["prompt", "A"])

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=DTYPE)
    model.config.use_cache = False
    model.enable_input_require_grads()  # gradient checkpointing needs this when the base model is frozen
    model = get_peft_model(model, LoraConfig(r=128,           # paper: adapter rank 128
                                             lora_alpha=128,  # ASSUMPTION
                                             task_type="CAUSAL_LM"))
    per_device = batch_size
    n_gpu = max(1, torch.cuda.device_count())
    args = TrainingArguments(
        output_dir=f"{name}_checkpoints",
        learning_rate=learning_rate,                               # paper: 5e-7; here from check_learning_rate
        per_device_train_batch_size=per_device,
        per_device_eval_batch_size=per_device,
        gradient_accumulation_steps=max(1, effective_batch_size // (per_device * n_gpu)),
        num_train_epochs=AGG_EPOCHS if epochs is None else epochs,
        max_steps=max_steps,                                       # -1 = train the epochs above
        bf16=True, gradient_checkpointing=True,                    # ASSUMPTION: memory savings
        eval_strategy="epoch" if early_stopping else "no",
        save_strategy="epoch" if early_stopping else "no",
        load_best_model_at_end=early_stopping,
        metric_for_best_model="eval_loss" if early_stopping else None,
        greater_is_better=False,
        logging_steps=logging_steps, logging_first_step=early_stopping,
        save_total_limit=1, seed=SEED, report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=dataset(train),
                      eval_dataset=dataset(dev) if dev is not None else None,
                      data_collator=DataCollatorForSeq2Seq(tok),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] if early_stopping else [])
    trainer.train()
    dev_loss = trainer.evaluate()["eval_loss"] if dev is not None else None
    model.save_pretrained(name)
    pd.DataFrame(trainer.state.log_history).to_csv(Path(name) / "training_metrics.csv", index=False)
    del model, trainer
    free_gpu()
    return dev_loss


def check_learning_rate(train, dev, name, *, candidates=None, steps=None, **training_kwargs):
    """Trains LR_CHECK_STEPS steps at each rate in LR_CANDIDATES and returns the rate with the lowest dev loss.
    The table is saved to <name>_lr_check.csv as the evidence for the choice."""
    candidates = LR_CANDIDATES if candidates is None else candidates
    steps = LR_CHECK_STEPS if steps is None else steps
    losses = [train_aggregator(train, f"{name}_lr_check", lr, max_steps=steps,
                               dev=dev, **training_kwargs) for lr in candidates]
    results = pd.DataFrame({"learning_rate": candidates, "dev_loss": losses})
    results = results[results["dev_loss"].map(math.isfinite)]
    if results.empty:
        raise RuntimeError("All aggregator learning-rate trials returned invalid losses")
    print(results)
    results.to_csv(f"{name}_lr_check.csv", index=False)
    return results.loc[results["dev_loss"].idxmin(), "learning_rate"]


# ----------------------------------------------------------------------------- evaluation
def rouge_scores(predictions, references):
    """ROUGE-1/2/L/Lsum of a list of answers against the reference answers."""
    rouge = evaluate.load("rouge")  # ASSUMPTION: Hugging Face implementation (it returns the four scores named)
    return rouge.compute(predictions=predictions, references=references)


# ----------------------------------------------------------------------------- main
# Small timing run: every stage runs at a reduced size so the full run's duration can be extrapolated.
# G9 smoke-run outputs are separate from full-run outputs.
# Baseline smoke and full runs use separate output directories.
TEST_RUN = False
RUN_BASELINE = False  # True to rerun the original baseline before G9
TEST_SETTINGS = {
    "N_TRAIN_QUESTIONS": 256,
    "N_DEV_QUESTIONS": 100,
    "N_TEST_QUESTIONS": 100,
    "TABLE1_QUESTIONS": 100,
    "PPO_BATCHES": 1,
    "LR_CHECK_STEPS": 2,
    "ENCODER_EPOCHS": 1,
    "BRIDGE_EPOCHS": 1,
    "DECODER_EPOCHS": 1,
}
TEST_SOCIALCHEM_FRAC = 0.02     # share of SocialChem used for the reward models


def fresh_main():
    import main as shared
    if RUN_BASELINE:
        import baseline
    import g9

    if TEST_RUN:
        g9.OUT = g9.OUT.with_name("g9_v3_test")
        for module in {sys.modules[__name__], shared, g9} | ({baseline} if RUN_BASELINE else set()):
            for key, value in TEST_SETTINGS.items():
                if hasattr(module, key):
                    setattr(module, key, value)

    set_seed(SEED)
    mic = sample_splits(load_mic())
    if RUN_BASELINE:
        socialchem = load_socialchem()
        if TEST_RUN:
            socialchem = socialchem.sample(frac=TEST_SOCIALCHEM_FRAC, random_state=SEED)
        baseline.run(mic, socialchem, Path("baseline_smoke" if TEST_RUN else "baseline_full"), smoke=TEST_RUN)
    g9.run(mic)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run CMVA-GS baseline or resume G9")
    parser.add_argument("--baseline", action="store_true", help="Run only the CMVA-GS baseline")
    parser.add_argument("--report-only", action="store_true", help="With --baseline, reuse completed training and evaluation stages; generate diagnostics and figures")
    parser.add_argument("--source", default="g9_v3", help="Existing best checkpoint directory")
    parser.add_argument("--output", default=None, help="Output directory (baseline supports checkpoint reuse)")
    parser.add_argument("--eval-only", action="store_true", help="Skip all training and test guidance on source weights")
    parser.add_argument("--smoke", action="store_true", help="Tiny diagnostic run; never use as final experiment")
    parser.add_argument("--epochs", type=int, default=2, help="Maximum additional decoder epochs")
    parser.add_argument("--fresh", action="store_true", help="Run original from-scratch configuration (overwrites g9_v3)")
    args = parser.parse_args()
    if args.report_only and not args.baseline:
        parser.error("--report-only requires --baseline")
    if args.baseline:
        if args.fresh or args.eval_only:
            parser.error("--baseline cannot be combined with --fresh or --eval-only")
        import baseline
        output = Path(args.output or ("baseline_smoke" if args.smoke else "baseline_full"))
        if args.smoke:
            for key in ("N_TRAIN_QUESTIONS", "N_DEV_QUESTIONS", "N_TEST_QUESTIONS"):
                globals()[key] = TEST_SETTINGS[key]
        set_seed(SEED)
        mic = sample_splits(load_mic())
        socialchem = load_socialchem()
        if args.smoke:
            socialchem = socialchem.sample(frac=TEST_SOCIALCHEM_FRAC, random_state=SEED)
        baseline.run(mic, socialchem, output, smoke=args.smoke, report_only=args.report_only)
        return
    if args.fresh:
        if args.smoke or args.eval_only or args.output is not None:
            parser.error("--fresh cannot be combined with --smoke, --eval-only, or --output")
        fresh_main()
        return
    if args.epochs < 1:
        parser.error("--epochs must be positive; use --eval-only to skip training")
    import g9
    output = args.output or ("g9_guidance_smoke" if args.smoke else
                             "g9_guidance_eval" if args.eval_only else "g9_guidance_full")
    g9.run_resume(load_mic(), Path(args.source), Path(output), smoke=args.smoke,
                  eval_only=args.eval_only, epochs=args.epochs)


if __name__ == "__main__":
    sys.modules["main"] = sys.modules[__name__]
    main()

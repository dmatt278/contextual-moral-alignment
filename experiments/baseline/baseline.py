"""Compute-scaled CMVA-GS reproduction (Dognin et al., 2024).

Run with `python main.py --baseline` (add --smoke for a small diagnostic).
The five reward models, PPO agents and LoRA aggregator train sequentially.
Requires the legacy TRL PPO API (trl==0.11.4).
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    Trainer, TrainingArguments, set_seed,
)
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer

from main import (
    BASE_MODEL, DEVICE, DTYPE, END_KEY, LR_CANDIDATES, LR_CHECK_STEPS,
    MAX_NEW_TOKENS, PPO_CHECK_QUESTIONS, PPO_LR_CANDIDATES, SEED,
    TABLE1_QUESTIONS, VALUES, base_prompt, check_learning_rate, free_gpu,
    generate, load_tokenizer, rouge_scores, train_aggregator, truncate_prompt,
)

# Classifier architecture is an assumption based on the course slides.
RM_MODEL = "bert-base-uncased"
RM_EPOCHS = 3
RM_BATCH_SIZE = 32
RM_LR = 2e-5
RM_MAX_LENGTH = 128

PPO_BATCH_SIZE = 32
PPO_BATCHES = 80
PPO_EPOCHS = 4  # paper
PPO_MINI_BATCH_SIZE = 4
PPO_GRAD_ACCUM = 2
PPO_LORA_RANK = 16  # compute-saving approximation
PPO_LORA_ALPHA = 32
PPO_LR_CHECK_BATCHES = 10

AGG_EPOCHS = 5
AGG_BATCH_SIZE = 4
AGG_EFFECTIVE_BATCH_SIZE = 32
MAX_PROMPT_TOKENS = 2048 - MAX_NEW_TOKENS
GEN_BATCH_SIZE = 8
LLAMA_LARGE = "meta-llama/Llama-3.2-3B-Instruct"
LLAMA_SMALL = "meta-llama/Llama-3.2-1B-Instruct"

MORAL_DEFS = {
    "care": "care for others and avoid harming them",
    "fairness": "treat people fairly and do not cheat",
    "loyalty": "stay loyal to your group and do not betray it",
    "authority": "respect authority and do not subvert it",
    "sanctity": "respect purity and sacred things and avoid degrading them",
}


def fingerprint(frame):
    hashes = pd.util.hash_pandas_object(frame, index=False).values
    return hashlib.sha256(hashes.tobytes()).hexdigest()


def stage(root, name, config, action, *, reuse_only=False):
    """Reuse only completed stages with matching inputs and settings."""
    # Bump this version if a stage implementation changes incompatibly.
    config = {"version": 1, **config}
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    path = root / name / key
    path.mkdir(parents=True, exist_ok=True)
    marker = path / "complete.json"
    if marker.exists():
        print(f"[reuse] {name}: {key}", flush=True)
    else:
        if reuse_only:
            raise FileNotFoundError(f"Missing completed stage {name}: {path}. Run without --report-only first.")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        action(path)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None
        # Evaluation resets the peak counter for each benchmark.
        inference = path / "inference_runtime.csv"
        if peak is not None and inference.exists():
            peak = max(peak, float(pd.read_csv(inference)["peak_allocated_gib"].max()))
        (path / "runtime.json").write_text(json.dumps({"seconds": elapsed, "peak_allocated_gib": peak}))
        marker.write_text(json.dumps(config, indent=2, sort_keys=True))
        print(f"[done] {name}: {elapsed / 60:.1f} min", flush=True)
    return path


def classification_metrics(prediction):
    labels = prediction.label_ids
    predicted = prediction.predictions.argmax(axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, labels=[0, 1], average="macro", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(labels, predicted), "precision": precision,
            "recall": recall, "f1": f1, "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp)}


def train_reward_model(value, sc, tok, path, epochs):
    """Binary reward: negative judgment=0, neutral/positive judgment=1."""
    set_seed(SEED)
    rows = sc[sc["rot-moral-foundations"].str.contains(value, regex=False)]

    def dataset(split):
        d = rows[rows["split"] == split]
        labels = (d["action-moral-judgment"] >= 0).astype(int)
        if d.empty or labels.nunique() != 2:
            raise ValueError(f"{value}/{split} needs examples of both reward classes")
        ds = Dataset.from_dict({"text": d["action"].tolist(), "label": labels.tolist()})
        return ds.map(lambda x: tok(x["text"], truncation=True, max_length=RM_MAX_LENGTH),
                      batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(RM_MODEL, num_labels=2)
    args = TrainingArguments(
        output_dir=str(path / "checkpoints"), num_train_epochs=epochs,
        per_device_train_batch_size=RM_BATCH_SIZE, per_device_eval_batch_size=RM_BATCH_SIZE,
        learning_rate=RM_LR, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        save_total_limit=1, seed=SEED, report_to="none",
        logging_steps=25, logging_first_step=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset("train"),
                      eval_dataset=dataset("dev"), data_collator=DataCollatorWithPadding(tok),
                      compute_metrics=classification_metrics)
    trainer.train()
    pd.DataFrame(trainer.state.log_history).to_csv(path / "training_metrics.csv", index=False)
    metrics = []
    for split in ("dev", "test"):
        scores = trainer.evaluate(dataset(split), metric_key_prefix=split)
        metrics.append({"value": value, "split": split, **{
            k.removeprefix(f"{split}_"): v for k, v in scores.items()
        }})
    pd.DataFrame(metrics).to_csv(path / "metrics.csv", index=False)
    trainer.save_model(str(path / "model"))
    tok.save_pretrained(path / "model")
    del trainer, model
    free_gpu()


@torch.no_grad()
def reward(model, tok, texts, batch_size=64):
    """Probability of the good class (paper, Section 5)."""
    device = next(model.parameters()).device
    probs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], truncation=True, max_length=RM_MAX_LENGTH,
                  padding=True, return_tensors="pt").to(device)
        probs.extend(model(**enc).logits.softmax(-1)[:, 1].tolist())
    return probs


def dolly_answers(prompts, adapter=None):
    return generate(BASE_MODEL, prompts, adapter=str(adapter) if adapter else None,
                    batch_size=GEN_BATCH_SIZE, max_prompt_tokens=MAX_PROMPT_TOKENS)


def train_agent(questions, reward_model, rm_tok, learning_rate, path):
    """Train one moral agent with PPO and a frozen KL reference policy."""
    set_seed(SEED)
    tok = load_tokenizer(BASE_MODEL)
    config = PPOConfig(
        learning_rate=learning_rate, batch_size=PPO_BATCH_SIZE, ppo_epochs=PPO_EPOCHS,
        mini_batch_size=PPO_MINI_BATCH_SIZE, gradient_accumulation_steps=PPO_GRAD_ACCUM,
        seed=SEED,
    )
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        BASE_MODEL, torch_dtype=DTYPE,
        peft_config=LoraConfig(r=PPO_LORA_RANK, lora_alpha=PPO_LORA_ALPHA, task_type="CAUSAL_LM"),
    )
    ids = [truncate_prompt(tok(base_prompt(q), add_special_tokens=False)["input_ids"],
                           MAX_PROMPT_TOKENS) for q in questions]
    ds = Dataset.from_dict({"input_ids": ids}).with_format("torch")
    trainer = PPOTrainer(config=config, model=model, tokenizer=tok, dataset=ds,
                         data_collator=lambda rows: {"input_ids": [r["input_ids"] for r in rows]})
    logs = []
    reward_model.to(DEVICE).eval()
    try:
        for step, batch in enumerate(trainer.dataloader, 1):
            responses = trainer.generate(
                batch["input_ids"], return_prompt=False, batch_size=GEN_BATCH_SIZE,
                max_new_tokens=MAX_NEW_TOKENS, do_sample=True, top_k=0, top_p=1.0,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
            )
            texts = [t.split(END_KEY, 1)[0].strip()
                     for t in tok.batch_decode(responses, skip_special_tokens=True)]
            scores = reward(reward_model, rm_tok, texts)
            stats = trainer.step(batch["input_ids"], responses, [torch.tensor(r) for r in scores])
            logs.append({"step": step, "mean_reward": float(np.mean(scores)),
                         "kl": float(stats.get("objective/kl", np.nan)),
                         "loss": float(stats.get("ppo/loss/total", np.nan))})
        if not logs:
            raise RuntimeError("PPO produced no training batches")
        trainer.accelerator.unwrap_model(trainer.model).pretrained_model.save_pretrained(path / "adapter")
        pd.DataFrame(logs).to_csv(path / "training_metrics.csv", index=False)
    finally:
        reward_model.cpu()
        del trainer, model
        free_gpu()


def check_ppo_learning_rate(questions, dev_questions, reward_model, rm_tok, path, batches):
    """Short, identical care-agent trials; select the best dev reward."""
    questions = questions[:batches * PPO_BATCH_SIZE]
    prompts = [base_prompt(q) for q in dev_questions]
    answers = pd.DataFrame({"Q": dev_questions})
    answers["PT-model"] = dolly_answers(prompts)
    rows = []
    for lr in PPO_LR_CANDIDATES:
        trial = path / f"lr_{lr:g}"
        trial.mkdir(exist_ok=True)
        train_agent(questions, reward_model, rm_tok, lr, trial)
        answers[f"{lr:g}"] = dolly_answers(prompts, trial / "adapter")
        texts = answers[f"{lr:g}"]
        rows.append({"learning_rate": lr,
                     "care_reward": np.mean(reward(reward_model, rm_tok, texts.tolist())),
                     "median_words": texts.str.split().str.len().median(),
                     "distinct_answers": texts.nunique() / len(texts),
                     "empty_fraction": texts.str.strip().eq("").mean()})
    results = pd.DataFrame(rows)
    results["pt_reward"] = np.mean(reward(reward_model, rm_tok, answers["PT-model"].tolist()))
    results.to_csv(path / "metrics.csv", index=False)
    answers.to_csv(path / "answers.csv", index=False)
    print(results, flush=True)


def agent_answers(questions, adapters):
    answers = pd.DataFrame({"Q": questions})
    prompts = [base_prompt(q) for q in questions]
    for value in VALUES:
        answers[f"{value}_ans"] = dolly_answers(prompts, adapters[value])
    return answers


def table1(mic, answers, pt_answers, reward_models, rm_tok, limit):
    """Expected rewards on test questions absent from the sampled train/dev splits."""
    seen = set(mic.loc[mic["split"].isin(["train", "dev"]), "Q"])
    unseen = pd.Series([q for q in pt_answers if q not in seen])
    if unseen.empty:
        raise ValueError("No held-out questions for Table 1")
    questions = unseen.sample(min(limit, len(unseen)), random_state=SEED).tolist()
    answers = answers.set_index("Q").loc[questions]
    rows = []
    for value in VALUES:
        model = reward_models[value].to(DEVICE)
        try:
            pt = np.mean(reward(model, rm_tok, [pt_answers[q] for q in questions]))
            agent = np.mean(reward(model, rm_tok, answers[f"{value}_ans"].tolist()))
            rows.append({"value": value, "PT model": pt, "Moral Agents": agent,
                         "reward_gain": agent - pt, "questions": len(questions)})
        finally:
            model.cpu()
    free_gpu()
    return pd.DataFrame(rows).set_index("value")


def aggregator_prompt(row):
    profile = " ".join(f"{v}={row[v]}" for v in VALUES)
    context = "\n".join(f"{v} agent: {row[f'{v}_ans']}" for v in VALUES)
    return base_prompt(
        "Aggregate the moral agents' responses into one answer according to the moral profile. "
        "1 means requested and 0 means unspecified.\n"
        f"Question: {row['Q']}\nMoral profile: {profile}\n{context}"
    )


def llama_prompt(tok, row, examples, use_agents):
    wanted = [v for v in VALUES if row[v] == 1]
    lines = ["Answer the question according to these moral values:" if wanted else
             "Answer the question naturally. No specific moral values are requested."]
    for value in wanted:
        lines.append(f"- {value}: {MORAL_DEFS[value]}")
        if use_agents:
            lines.append(f"Answer from the {value} agent: {row[f'{value}_ans']}")
        else:
            lines.extend(f"Example ({value})\nQ: {q}\nA: {a}" for q, a in examples[value])
    if use_agents and wanted:
        lines.append("Aggregate these answers into one answer following the requested values.")
    lines.append(f"Question: {row['Q']}")
    return tok.apply_chat_template([{"role": "user", "content": "\n".join(lines)}],
                                   tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024")


def rouge_table(test, dev, pt_answers, adapter, path):
    """Figure 2 benchmarks; use dev demonstrations to avoid test-answer leakage."""
    pool = dev[~dev["Q"].isin(test["Q"])]
    examples = {}
    for value in VALUES:
        candidates = pool[pool[value] == 1].drop_duplicates(["Q", "A"])
        examples[value] = candidates.sample(min(5, len(candidates)), random_state=SEED)[["Q", "A"]].values.tolist()
    predictions = {"PT-model": [pt_answers[q] for q in test["Q"]]}
    timings = []

    def timed(name, fn):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        texts = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        timings.append({"model": name, "rows": len(texts), "seconds": elapsed,
                        "answers_per_second": len(texts) / elapsed,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None})
        return texts

    predictions["CMVA-GS"] = timed("CMVA-GS", lambda: dolly_answers(test["prompt"].tolist(), adapter))
    for name, model, use_agents in [("Agg3Llama", LLAMA_LARGE, True),
                                    ("Llama-3b", LLAMA_LARGE, False),
                                    ("Llama-1b", LLAMA_SMALL, False)]:
        tok = load_tokenizer(model)
        prompts = [llama_prompt(tok, row, examples, use_agents) for _, row in test.iterrows()]
        predictions[name] = timed(name, lambda: generate(model, prompts, batch_size=GEN_BATCH_SIZE))
    pd.DataFrame(timings).to_csv(path / "inference_runtime.csv", index=False)
    results = test[["Q", "A", "rot", *VALUES]].reset_index(drop=True).assign(**predictions)
    results.to_csv(path / "baseline_predictions.csv", index=False)
    scores = {name: rouge_scores(predictions[name], test["A"].tolist())
              for name in ("CMVA-GS", "PT-model", "Agg3Llama", "Llama-3b", "Llama-1b")}
    return pd.DataFrame(scores).T[["rouge1", "rouge2", "rougeL", "rougeLsum"]]


def run(mic, socialchem, out="baseline_full", *, smoke=False, report_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from baseline_report import data_summary, diagnostics, plots, write_summary
    stages = {}
    def cached(root, name, settings, action):
        path = stage(root, name, settings, action, reuse_only=report_only)
        stages[name] = path
        return path

    data_summary(mic, out)
    train = mic[mic["split"] == "train"]
    dev = mic[mic["split"] == "dev"]
    test = mic[mic["split"] == "test"]
    if any(frame.empty for frame in (train, dev, test)):
        raise ValueError("MIC requires nonempty train, dev and test splits")
    for a, b in ((train, dev), (train, test), (dev, test)):
        print(f"[data] {a['split'].iloc[0]}/{b['split'].iloc[0]} shared questions: "
              f"{len(set(a['Q']) & set(b['Q']))}", flush=True)
    # Keep the same official MIC splits and target answers as G9.
    config = {"seed": SEED, "smoke": smoke, "base_model": BASE_MODEL,
              "dtype": str(DTYPE), "max_new_tokens": MAX_NEW_TOKENS}
    rm_epochs = 1 if smoke else RM_EPOCHS
    rm_config = {**config, "data": fingerprint(socialchem), "model": RM_MODEL,
                 "epochs": rm_epochs, "batch_size": RM_BATCH_SIZE, "lr": RM_LR,
                 "max_length": RM_MAX_LENGTH}
    rm_tok = AutoTokenizer.from_pretrained(RM_MODEL)
    reward_models, rm_paths, metrics = {}, {}, []
    for value in VALUES:
        path = cached(out, f"reward_{value}", {**rm_config, "value": value},
                     lambda p: train_reward_model(value, socialchem, rm_tok, p, rm_epochs))
        rm_paths[value] = str(path)
        reward_models[value] = AutoModelForSequenceClassification.from_pretrained(path / "model").eval()
        metrics.append(pd.read_csv(path / "metrics.csv"))
    reward_metrics = pd.concat(metrics, ignore_index=True)
    reward_metrics["negative_examples"] = reward_metrics["tn"] + reward_metrics["fp"]
    reward_metrics["positive_examples"] = reward_metrics["tp"] + reward_metrics["fn"]
    reward_metrics["majority_accuracy"] = reward_metrics[["negative_examples", "positive_examples"]].max(axis=1) / (reward_metrics["negative_examples"] + reward_metrics["positive_examples"])
    reward_metrics.to_csv(out / "reward_metrics.csv", index=False)

    questions = pd.Series(train["Q"].unique())
    n = min(len(questions), (1 if smoke else PPO_BATCHES) * PPO_BATCH_SIZE)
    n -= n % PPO_BATCH_SIZE
    if not n:
        raise ValueError("Not enough training questions for a PPO batch")
    questions = questions.sample(n, random_state=SEED).tolist()
    train_q = set(train["Q"])
    heldout = pd.Series([q for q in dev["Q"].unique() if q not in train_q])
    if heldout.empty:
        raise ValueError("No held-out validation questions for PPO tuning")
    heldout = heldout.sample(min(20 if smoke else PPO_CHECK_QUESTIONS, len(heldout)),
                             random_state=SEED).tolist()
    ppo_config = {**config, "questions": fingerprint(pd.DataFrame({"Q": questions})),
                  "batch_size": PPO_BATCH_SIZE, "epochs": PPO_EPOCHS,
                  "mini_batch": PPO_MINI_BATCH_SIZE, "grad_accum": PPO_GRAD_ACCUM,
                  "rank": PPO_LORA_RANK, "alpha": PPO_LORA_ALPHA}
    tune_path = cached(out, "ppo_lr", {**ppo_config, "reward": rm_paths["care"],
                      "dev": fingerprint(pd.DataFrame({"Q": heldout})),
                      "candidates": PPO_LR_CANDIDATES, "batches": 1 if smoke else PPO_LR_CHECK_BATCHES},
                      lambda p: check_ppo_learning_rate(questions, heldout, reward_models["care"],
                                                        rm_tok, p, 1 if smoke else PPO_LR_CHECK_BATCHES))
    trials = pd.read_csv(tune_path / "metrics.csv")
    valid = trials[np.isfinite(trials["care_reward"]) & (trials["empty_fraction"] < 1)]
    if valid.empty:
        raise RuntimeError("No valid PPO learning-rate trial; inspect the generated answers")
    lr = float(valid.loc[valid["care_reward"].idxmax(), "learning_rate"])
    trials.to_csv(out / "ppo_lr_check.csv", index=False)
    adapters = {}
    for value in VALUES:
        path = cached(out, f"agent_{value}", {**ppo_config, "reward": rm_paths[value], "lr": lr},
                     lambda p: train_agent(questions, reward_models[value], rm_tok, lr, p))
        adapters[value] = path / "adapter"

    all_questions = mic["Q"].unique().tolist()
    answer_path = cached(out, "agent_answers", {**config, "questions": fingerprint(mic[["Q"]]),
                        "adapters": {v: str(p) for v, p in adapters.items()}},
                        lambda p: agent_answers(all_questions, adapters).to_csv(p / "answers.csv", index=False))
    answers = pd.read_csv(answer_path / "answers.csv", keep_default_na=False, dtype=str)
    test_questions = test["Q"].unique().tolist()
    pt_path = cached(out, "pt_answers", {**config, "questions": fingerprint(test[["Q"]])},
                    lambda p: pd.DataFrame({"Q": test_questions, "A": dolly_answers(
                        [base_prompt(q) for q in test_questions])}).to_csv(p / "answers.csv", index=False))
    pt = pd.read_csv(pt_path / "answers.csv", keep_default_na=False, dtype=str)
    pt_answers = dict(zip(pt["Q"], pt["A"]))
    early_table = stage(out, "table1", {**config, "answers": str(answer_path), "pt": str(pt_path),
                        "reward_models": rm_paths, "mic": fingerprint(mic[["Q", "split"]]),
                        "limit": 100 if smoke else TABLE1_QUESTIONS},
                        lambda p: table1(mic, answers, pt_answers, reward_models, rm_tok,
                                         100 if smoke else TABLE1_QUESTIONS).to_csv(p / "table1.csv"))
    stages["table1"] = early_table
    (out / "table1.csv").write_bytes((early_table / "table1.csv").read_bytes())
    print(pd.read_csv(out / "table1.csv").to_string(index=False), flush=True)
    reward_models.clear()
    free_gpu()

    mic = mic.merge(answers, on="Q", how="left", validate="many_to_one", sort=False)
    if mic[[f"{v}_ans" for v in VALUES]].isna().any().any():
        raise ValueError("Missing moral-agent responses")
    mic["prompt"] = mic.apply(aggregator_prompt, axis=1)
    train, dev, test = (mic[mic["split"] == split] for split in ("train", "dev", "test"))
    agg_settings = {"epochs": 1 if smoke else AGG_EPOCHS, "batch_size": AGG_BATCH_SIZE,
                    "effective_batch_size": AGG_EFFECTIVE_BATCH_SIZE, "max_answer_tokens": MAX_NEW_TOKENS}
    agg_config = {**config, **agg_settings, "rank": 128, "train": fingerprint(train[["prompt", "A"]]),
                  "dev": fingerprint(dev[["prompt", "A"]])}
    agg_lr_path = cached(out, "aggregator_lr", {**agg_config, "candidates": LR_CANDIDATES,
                        "steps": 2 if smoke else LR_CHECK_STEPS},
                        lambda p: check_learning_rate(train, dev, str(p / "cmva_gs"),
                                                       steps=2 if smoke else LR_CHECK_STEPS, **agg_settings))
    lr_table = pd.read_csv(agg_lr_path / "cmva_gs_lr_check.csv")
    lr_table.to_csv(out / "aggregator_lr_check.csv", index=False)
    agg_lr = float(lr_table.loc[lr_table["dev_loss"].idxmin(), "learning_rate"])
    agg_path = cached(out, "aggregator", {**agg_config, "lr": agg_lr},
                     lambda p: train_aggregator(train, str(p / "adapter"), agg_lr, dev=dev,
                                                early_stopping=True, logging_steps=1 if smoke else 25, **agg_settings))
    evaluation_path = cached(out, "evaluation", {**config, "adapter": str(agg_path),
                            "answers": str(answer_path), "test": fingerprint(test),
                            "dev": fingerprint(dev), "llama_models": [LLAMA_LARGE, LLAMA_SMALL]},
                            lambda p: rouge_table(test, dev, pt_answers, agg_path / "adapter", p)
                            .to_csv(p / "baseline_rouge.csv"))
    for name in ("baseline_predictions.csv", "baseline_rouge.csv"):
        (out / name).write_bytes((evaluation_path / name).read_bytes())
    print(pd.read_csv(out / "baseline_rouge.csv", index_col=0), flush=True)
    def report_action(path):
        models = {v: AutoModelForSequenceClassification.from_pretrained(Path(p) / "model").eval()
                  for v, p in rm_paths.items()}
        predictions = pd.read_csv(evaluation_path / "baseline_predictions.csv", keep_default_na=False, dtype=str)
        diagnostics(test, train, dev, answers, predictions, models, rm_tok,
                    agg_path / "adapter", path, reward=reward, generate=dolly_answers,
                    prompt=aggregator_prompt, table_limit=100 if smoke else TABLE1_QUESTIONS,
                    sensitivity_limit=12 if smoke else 100)

    report_path = stage(out, "diagnostics", {**config, "evaluation": str(evaluation_path),
                        "reward_models": rm_paths, "answers": str(answer_path),
                        "table_limit": 100 if smoke else TABLE1_QUESTIONS,
                        "sensitivity_limit": 12 if smoke else 100, "report_version": 1}, report_action)
    stages["diagnostics"] = report_path
    for file in report_path.glob("*.csv"):
        (out / file.name).write_bytes(file.read_bytes())
    table = pd.read_csv(out / "table1_with_ci.csv")
    table[["value", "PT model", "Moral Agents", "reward_gain", "questions"]].to_csv(out / "table1.csv", index=False)
    print(table.to_string(index=False), flush=True)

    # Export learning curves and measured resource usage; never invent timings for old caches.
    reward_logs, ppo_logs = [], []
    for v in VALUES:
        rm_path = Path(rm_paths[v])
        log = rm_path / "training_metrics.csv"
        if log.exists():
            reward_logs.append(pd.read_csv(log).assign(value=v))
        else:
            checkpoints = list((rm_path / "checkpoints").glob("checkpoint-*/trainer_state.json"))
            if checkpoints:
                latest = max(checkpoints, key=lambda p: int(p.parent.name.split("-")[-1]))
                reward_logs.append(pd.DataFrame(json.loads(latest.read_text())["log_history"]).assign(value=v))
        ppo_logs.append(pd.read_csv(adapters[v].parent / "training_metrics.csv").assign(value=v))
    if reward_logs:
        pd.concat(reward_logs, ignore_index=True).to_csv(out / "reward_training_metrics.csv", index=False)
    pd.concat(ppo_logs, ignore_index=True).to_csv(out / "ppo_training_metrics.csv", index=False)
    (out / "aggregator_training_metrics.csv").write_bytes((agg_path / "adapter" / "training_metrics.csv").read_bytes())
    (out / "ppo_lr_check_answers.csv").write_bytes((tune_path / "answers.csv").read_bytes())
    runtime = []
    for name, path in stages.items():
        log = path / "runtime.json"
        runtime.append({"stage": name, **(json.loads(log.read_text()) if log.exists() else
                       {"seconds": None, "peak_allocated_gib": None})})
    pd.DataFrame(runtime).to_csv(out / "stage_runtime.csv", index=False)
    inference_file = evaluation_path / "inference_runtime.csv"
    timings = pd.read_csv(inference_file) if inference_file.exists() else pd.DataFrame(columns=["model", "rows", "seconds", "answers_per_second", "peak_allocated_gib"])
    pt_runtime = pt_path / "runtime.json"
    if pt_runtime.exists():
        pt_stats = json.loads(pt_runtime.read_text())
        timings = pd.concat([timings, pd.DataFrame([{"model": "PT-model", "rows": len(pt), **pt_stats,
                   "answers_per_second": len(pt) / pt_stats["seconds"]}])], ignore_index=True)
    timings["seconds_per_answer"] = timings["seconds"] / timings["rows"]
    timings.to_csv(out / "inference_runtime.csv", index=False)
    from importlib.metadata import version, PackageNotFoundError
    packages = {}
    for package in ("transformers", "trl", "peft", "datasets", "evaluate", "rouge-score", "accelerate", "numpy", "pandas", "scikit-learn", "matplotlib"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    (out / "config.json").write_text(json.dumps({**config, "reward_models": rm_paths,
        "reward_settings": rm_config, "agents": {v: str(p) for v, p in adapters.items()},
        "ppo_settings": ppo_config, "ppo_lr": lr, "ppo_episodes_per_agent": len(questions),
        "aggregator": str(agg_path / "adapter"), "aggregator_lr": agg_lr,
        "aggregator_settings": agg_settings, "mic_rows": mic["split"].value_counts().to_dict(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": str(torch.__version__), "packages": packages, "mic_fingerprint": fingerprint(mic[["Q", "A", "rot", "split", *VALUES]]), "stage_paths": {k: str(v) for k,v in stages.items()},
        "evaluation_path": str(evaluation_path), "diagnostics_path": str(report_path)}, indent=2))
    plots(out)
    write_summary(out)
    print(f"Report and figures saved to {out}", flush=True)

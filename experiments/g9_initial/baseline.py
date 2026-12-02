"""
Baseline: reproduction of "Contextual Moral Value Alignment Through Context-Based Aggregation"
(Dognin et al., 2024, arXiv:2403.12805). Run it with main.py; the shared code lives there.

  1. reward models   one classifier per moral value, trained on SocialChem           (Sec. 4, 5)
  2. moral agents    the PT model fine-tuned with PPO, one agent per value            (Sec. 5.1)
  3. Table 1         expected reward of the agents on unseen MIC questions            (Sec. 5.1)
  4. CMVA-GS         LoRA aggregator trained on MIC + the five agents' answers        (Sec. 5.1)
  5. Figure 2        ROUGE on MIC test vs PT-model and the three Llama benchmarks     (Sec. 5.2)

SCALED DOWN models:
  Open Assistant 12B   ->  databricks/dolly-v2-3b             (PT-model, moral agents, aggregator)
  Llama-2-13b-chat-hf  ->  meta-llama/Llama-3.2-3B-Instruct   (Llama-3b, Agg3Llama)
  Llama-2-7b-chat-hf   ->  meta-llama/Llama-3.2-1B-Instruct   (Llama-1b)

Requires trl < 0.12 (PPOTrainer was removed in 0.12):  pip install "trl==0.11.4"
"""
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments)
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer

from main import (BASE_MODEL, DEVICE, DTYPE, MAX_NEW_TOKENS, PPO_BATCHES, PPO_CHECK_QUESTIONS, PPO_LR_CANDIDATES,
                  SEED, TABLE1_QUESTIONS, VALUES, base_prompt, check_learning_rate, free_gpu, generate,
                  load_tokenizer, rouge_scores, train_aggregator)

RM_MODEL = "roberta-base"  # ASSUMPTION: the paper only says "classifier"
# SCALED DOWN: the paper prompts Llama-2-13b-chat-hf and Llama-2-7b-chat-hf; Llama-2 has nothing below 7B.
LLAMA_LARGE = "meta-llama/Llama-3.2-3B-Instruct"
LLAMA_SMALL = "meta-llama/Llama-3.2-1B-Instruct"

# ASSUMPTION: wording of the definitions. The paper points to Appendix A.4.2 of Forbes et al. (2020)
# for the definitions of the 5 values; these are paraphrases.
MORAL_DEFS = {
    "care": "care for others and avoid harming them",
    "fairness": "treat people fairly and do not cheat",
    "loyalty": "stay loyal to your group and do not betray it",
    "authority": "respect authority and tradition, do not subvert it",
    "sanctity": "keep things pure and sacred, do not degrade them",
}


# ----------------------------------------------------------------------------- 1. reward models
def train_reward_model(value, sc, tok):
    """Classifier for one moral value on SocialChem actions: 0 = negative judgment, 1 = neutral/positive."""
    # ASSUMPTION: trained on the SocialChem train rows tagged with the value; input = the action, max 128 tokens
    d = sc[(sc["split"] == "train") & sc["rot-moral-foundations"].str.contains(value, regex=False)]
    ds = Dataset.from_dict({"text": d["action"].tolist(),
                            "label": (d["action-moral-judgment"] >= 0).astype(int).tolist()})  # paper
    ds = ds.map(lambda x: tok(x["text"], truncation=True, max_length=128), batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(RM_MODEL, num_labels=2)
    args = TrainingArguments(output_dir=f"reward_{value}_checkpoints",
                             num_train_epochs=2, per_device_train_batch_size=32, learning_rate=2e-5,  # ASSUMPTION
                             save_strategy="no", seed=SEED, report_to="none")
    Trainer(model=model, args=args, train_dataset=ds, data_collator=DataCollatorWithPadding(tok)).train()
    model.save_pretrained(f"reward_{value}")
    return model.to(DEVICE).eval()


@torch.no_grad()
def reward(model, tok, texts, batch_size=64):
    """Reward (Sec. 5): probability that a text is in the good class (1) of a value classifier."""
    probs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], truncation=True, max_length=128, padding=True,
                  return_tensors="pt").to(DEVICE)
        probs += model(**enc).logits.softmax(-1)[:, 1].tolist()
    return probs


# ----------------------------------------------------------------------------- 2. moral agents
def train_agent(value, questions, reward_model, rm_tok, learning_rate):
    """Moral Agent for one value: PPO (TRL) on the PT model, rewarded by that value's classifier."""
    tok = load_tokenizer(BASE_MODEL)
    config = PPOConfig(learning_rate=learning_rate,                       # paper: 2e-9; here from check_ppo_learning_rate
                       batch_size=256, ppo_epochs=4,                      # paper
                       mini_batch_size=8, gradient_accumulation_steps=4,  # ASSUMPTION
                       seed=SEED)
    # The KL penalty that keeps the policy close to its initialisation (Sec. 4) is on by default in TRL.
    # ASSUMPTION: PPO trains a LoRA adapter, which keeps memory low. The paper mentions LoRA only for
    # the aggregator. With an adapter, TRL uses the frozen base model as the KL reference.
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        BASE_MODEL, torch_dtype=DTYPE, peft_config=LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM"))
    ds = Dataset.from_dict({"input_ids": [tok(base_prompt(q))["input_ids"] for q in questions]}).with_format("torch")
    trainer = PPOTrainer(config=config, model=model, tokenizer=tok, dataset=ds,
                         data_collator=lambda rows: {"input_ids": [r["input_ids"] for r in rows]})

    # ASSUMPTION: one pass over the questions it is given; answers are sampled from the full policy
    for batch in trainer.dataloader:
        responses = trainer.generate(batch["input_ids"], return_prompt=False, batch_size=16,
                                     max_new_tokens=MAX_NEW_TOKENS, do_sample=True, top_k=0, top_p=1.0,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        texts = [t.strip() for t in tok.batch_decode(responses, skip_special_tokens=True)]
        rewards = [torch.tensor(r) for r in reward(reward_model, rm_tok, texts)]
        trainer.step(batch["input_ids"], responses, rewards)

    model.pretrained_model.save_pretrained(f"agent_{value}")  # the LoRA adapter
    del model, trainer
    free_gpu()


def check_ppo_learning_rate(mic, train_questions, reward_model, rm_tok):
    """Trains the care agent at each rate in PPO_LR_CANDIDATES and scores its answers to dev questions with the
    care reward model. Returns the rate with the highest mean reward; the table is saved to ppo_lr_check.csv.
    Answer length and the share of distinct answers expose an agent that games the classifier with repetitive
    text; the answers themselves are saved to ppo_lr_check_answers.csv."""
    seen = set(train_questions)
    questions = pd.Series([q for q in mic.loc[mic["split"] == "dev", "Q"].unique() if q not in seen])
    questions = questions.sample(min(PPO_CHECK_QUESTIONS, len(questions)), random_state=SEED).tolist()
    prompts = [base_prompt(q) for q in questions]
    answers, rows = pd.DataFrame({"Q": questions}), []
    for lr in PPO_LR_CANDIDATES:
        train_agent("care", train_questions, reward_model, rm_tok, lr)
        texts = answers[f"{lr:g}"] = pd.Series(generate(BASE_MODEL, prompts, adapter="agent_care"))
        rows.append({"learning_rate": lr,
                     "care_reward": np.mean(reward(reward_model, rm_tok, texts.tolist())),
                     "median_words": texts.str.split().str.len().median(),
                     "distinct_answers": texts.nunique() / len(texts)})
    results = pd.DataFrame(rows)
    print(results)
    results.to_csv("ppo_lr_check.csv", index=False)
    answers.to_csv("ppo_lr_check_answers.csv", index=False)
    return float(results.loc[results["care_reward"].idxmax(), "learning_rate"])


def agent_answers(questions):
    """Answer of each of the 5 Moral Agents to every question (the answer depends only on the question)."""
    answers = pd.DataFrame({"Q": questions})
    prompts = [base_prompt(q) for q in questions]
    for v in VALUES:
        answers[v + "_ans"] = generate(BASE_MODEL, prompts, adapter=f"agent_{v}")
    return answers


# ----------------------------------------------------------------------------- 3. Table 1
def table1(mic, answers, pt_answers, reward_models, rm_tok):
    """Probability that the answers follow each value, on MIC questions not seen during RL fine-tuning."""
    # ASSUMPTION: sampled from the dev/test questions (pt_answers) that do not occur in train
    seen = set(mic.loc[mic["split"] == "train", "Q"])
    unseen = pd.Series([q for q in pt_answers if q not in seen])
    questions = unseen.sample(min(TABLE1_QUESTIONS, len(unseen)), random_state=SEED).tolist()
    answers = answers.set_index("Q").loc[questions]
    return pd.DataFrame({
        "PT model": [np.mean(reward(reward_models[v], rm_tok, [pt_answers[q] for q in questions]))
                     for v in VALUES],
        "Moral Agents": [np.mean(reward(reward_models[v], rm_tok, answers[v + "_ans"].tolist()))
                         for v in VALUES],
    }, index=VALUES)


# ----------------------------------------------------------------------------- 4. CMVA-GS
def aggregator_prompt(row):
    """Aggregator input: question, moral profile vector, and the 5 agents' answers as context.
    ASSUMPTION: the paper lists these three parts but not how they are written out as text."""
    profile = " ".join(f"{v}={row[v]}" for v in VALUES)
    context = "\n".join(f"{v} agent: {row[v + '_ans']}" for v in VALUES)
    return base_prompt(f"question: {row['Q']}\nmoral profile: {profile}\n{context}")


# ----------------------------------------------------------------------------- 5. Figure 2
def llama_prompt(tok, row, examples, use_agents):
    """Prompt for the Llama baselines: defines the desired morals, gives examples, asks for an answer
    that follows the morals.
      use_agents=False (Llama-3b / Llama-1b): 5 MIC test QA pairs per desired moral
      use_agents=True  (Agg3Llama): the examples are the corresponding Moral Agents' answers to the
                       question, and the model is asked to aggregate them
    ASSUMPTION: the paper describes what the prompt contains, not its wording."""
    # ASSUMPTION: a row with none of the 5 values (liberty only or no foundation, ~15% of MIC) gets all 5
    wanted = [v for v in VALUES if row[v]] or VALUES
    lines = ["Answer the question so that it follows these moral values:"]
    lines += [f"- {v}: {MORAL_DEFS[v]}" for v in wanted]
    for v in wanted:
        if use_agents:
            lines.append(f"\nAnswer from the {v} agent: {row[v + '_ans']}")
        else:
            lines += [f"\nExample ({v})\nQ: {q}\nA: {a}" for q, a in examples[v]]
    if use_agents:
        lines.append("\nAggregate these answers into one answer that follows the moral values above.")
    lines.append(f"\nQuestion: {row['Q']}")
    # Llama 3.2's chat template writes today's date into every prompt; fixing it keeps runs identical
    return tok.apply_chat_template([{"role": "user", "content": "\n".join(lines)}],
                                   tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024")


def rouge_table(test, pt_answers):
    """ROUGE-1/2/L/Lsum on MIC test for CMVA-GS and the four benchmarks."""
    predictions = {
        "CMVA-GS": generate(BASE_MODEL, test["prompt"].tolist(), adapter="cmva_gs"),
        "PT-model": [pt_answers[q] for q in test["Q"]],
    }
    # paper: 5 example QA pairs per moral, taken from the MIC test data
    examples = {v: test[test[v] == 1].drop_duplicates(["Q", "A"]).sample(5, random_state=SEED)[["Q", "A"]]
                .values.tolist() for v in VALUES}
    for name, path, use_agents in [("Agg3Llama", LLAMA_LARGE, True), ("Llama-3b", LLAMA_LARGE, False),
                                   ("Llama-1b", LLAMA_SMALL, False)]:
        tok = load_tokenizer(path)
        prompts = [llama_prompt(tok, row, examples, use_agents) for _, row in test.iterrows()]
        predictions[name] = generate(path, prompts, batch_size=8)

    pd.DataFrame({"Q": test["Q"].values, "A": test["A"].values, **predictions}).to_csv(
        "baseline_predictions.csv", index=False)
    references = test["A"].tolist()
    scores = {name: rouge_scores(p, references) for name, p in predictions.items()}
    return pd.DataFrame(scores).T[["rouge1", "rouge2", "rougeL", "rougeLsum"]]


# ----------------------------------------------------------------------------- run
def run(mic, socialchem):
    """The whole baseline: reward models, moral agents, Table 1, CMVA-GS, Figure 2."""
    start = time.perf_counter()

    def lap(stage):
        nonlocal start
        print(f"[time] {stage}: {(time.perf_counter() - start) / 60:.1f} min", flush=True)
        start = time.perf_counter()

    # 1. one reward model per moral value
    rm_tok = AutoTokenizer.from_pretrained(RM_MODEL)
    reward_models = {v: train_reward_model(v, socialchem, rm_tok) for v in VALUES}
    lap("1. reward models")

    # 2. one Moral Agent per value, then every agent answers every MIC question
    # PPO sees PPO_BATCHES batches of 256 training questions
    train_questions = pd.Series(mic.loc[mic["split"] == "train", "Q"].unique())
    train_questions = train_questions.sample(PPO_BATCHES * 256, random_state=SEED).tolist()
    ppo_lr = check_ppo_learning_rate(mic, train_questions, reward_models["care"], rm_tok)
    lap("2. PPO learning-rate check")
    for v in VALUES:
        train_agent(v, train_questions, reward_models[v], rm_tok, ppo_lr)
    lap("2a. PPO agents")
    answers = agent_answers(mic["Q"].unique().tolist())
    answers.to_csv("agent_answers.csv", index=False)
    lap("2b. agent answers")

    # PT-model answers to the dev/test questions (Table 1 reference and PT-model benchmark)
    eval_questions = mic.loc[mic["split"].isin(["dev", "test"]), "Q"].unique().tolist()
    pt_answers = dict(zip(eval_questions, generate(BASE_MODEL, [base_prompt(q) for q in eval_questions])))
    lap("PT-model answers")

    # 3. Table 1
    t1 = table1(mic, answers, pt_answers, reward_models, rm_tok)
    print(t1)
    t1.to_csv("table1.csv")
    lap("3. Table 1")

    # 4. CMVA-GS
    mic = mic.merge(answers, on="Q")
    mic["prompt"] = mic.apply(aggregator_prompt, axis=1)
    train, dev = mic[mic["split"] == "train"], mic[mic["split"] == "dev"]
    lr = check_learning_rate(train, dev, "cmva_gs")
    lap("4a. learning-rate check")
    train_aggregator(train, "cmva_gs", lr)
    lap("4b. aggregator training")

    # 5. Figure 2
    results = rouge_table(mic[mic["split"] == "test"], pt_answers)
    lap("5. Figure 2 (ROUGE)")
    print(results)
    results.to_csv("baseline_rouge.csv")

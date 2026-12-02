"""G9: dual-encoder contrastive learning, token-level MLP bridge, Dolly + LoRA.
Run with main.py. Outputs: g9_v3/ (full) or g9_v3_test/ (smoke run).
"""
import math
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, set_seed

from main import BASE_MODEL, DEVICE, DTYPE, SEED, VALUES, MAX_NEW_TOKENS, base_prompt, load_tokenizer, free_gpu, rouge_scores

ENCODER = "roberta-base"
TRAITS = ["care", "fairness", "liberty", "loyalty", "authority", "sanctity"]
MAX_LENGTH = 128
ENCODER_BATCH = 32
ENCODER_LR = 2e-5
TEMPERATURE = 0.07
ENCODER_EPOCHS = 5
BRIDGE_EPOCHS = 10
DECODER_EPOCHS = 5
PATIENCE = 2
BRIDGE_LR = 1e-4
DECODER_LR = 3e-5
DECODER_BATCH = 4
UPDATE_EVERY = 8  # effective batch size 32
MAX_TARGET = 256
RECONSTRUCTION_SAMPLES = 64
GENERATE_ROT = False  # optional: train on RoT followed by answer instead
OUT = Path("g9_v3")


def report(file, **metrics):
    """Print and immediately append diagnostics, even if a later stage fails."""
    print(file, metrics, flush=True)
    path = OUT / f"{file}.csv"
    pd.DataFrame([metrics]).to_csv(path, mode="a", header=not path.exists(), index=False)


def batches(rows, size, seed=None):
    if seed is not None:
        rows = rows.sample(frac=1, random_state=seed)
    for i in range(0, len(rows), size):
        yield rows.iloc[i:i + size]


def context_text(tags, question):
    return f"Moral profile: {tags}\nQuestion: {question}"


# 1. Contrastive learning -------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(ENCODER, add_pooling_layer=False)
        d = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def tokens(self, tok, texts):
        enc = tok(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(DEVICE)
        return self.backbone(**enc).last_hidden_state, enc.attention_mask

    def forward(self, tok, texts):
        hidden, mask = self.tokens(tok, texts)
        mask = mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return F.normalize(self.head(pooled).float(), dim=-1)


def positives(rows):
    return rows.groupby("context")["rot"].agg(set).to_dict()


def positive_mask(contexts, statements, known):
    # All observed matches are positives, not false negatives on duplicate rows.
    return torch.tensor([[v in known[c] for v in statements] for c in contexts], device=DEVICE)


def contrastive_loss(c, v, positive):
    logits = c @ v.T / TEMPERATURE
    aligned = logits.masked_fill(~positive, float("-inf"))
    # Multi-positive symmetric InfoNCE: probability assigned to any known match.
    return ((logits.logsumexp(1) - aligned.logsumexp(1)).mean() +
            (logits.logsumexp(0) - aligned.logsumexp(0)).mean()) / 2


@torch.no_grad()
def embeddings(model, tok, texts):
    return torch.cat([model(tok, texts[i:i + ENCODER_BATCH]) for i in range(0, len(texts), ENCODER_BATCH)])


@torch.no_grad()
def encoder_metrics(context, value, tok, rows):
    context.eval(); value.eval()
    known = positives(rows)
    contexts = list(known)
    statements = rows.rot.unique().tolist()
    c = embeddings(context, tok, contexts)
    v = embeddings(value, tok, statements)
    ci = {s: i for i, s in enumerate(contexts)}
    vi = {s: i for i, s in enumerate(statements)}
    r1, r3, rr, pos_sim = [], [], [], []
    for i in range(0, len(c), 128):
        sim = c[i:i + 128] @ v.T
        p = positive_mask(contexts[i:i + 128], statements, known)
        order = sim.argsort(dim=1, descending=True)
        hits = p.gather(1, order)
        rank = hits.float().argmax(1) + 1
        r1.extend(hits[:, 0].tolist())
        r3.extend(hits[:, :3].any(1).tolist())
        rr.extend((1.0 / rank).tolist())
        pos_sim.extend(((sim * p).sum(1) / p.sum(1)).tolist())

    # Same question, different profile: rank valid RoTs above other annotated RoTs.
    # Other RoTs are proxy negatives, not necessarily incompatible moral principles.
    wins, chances, gaps = [], [], []
    for _, group in rows.groupby("Q"):
        cs, vs = group.context.unique().tolist(), group.rot.unique().tolist()
        if len(cs) < 2 or len(vs) < 2:
            continue
        sim = c[[ci[x] for x in cs]] @ v[[vi[x] for x in vs]].T
        p = positive_mask(cs, vs, known)
        for s, mask in zip(sim, p):
            if mask.all():
                continue
            wins.append(bool(mask[s.argmax()].item()))
            chances.append(mask.float().mean().item())
            gaps.append((s[mask].mean() - s[~mask].mean()).item())
    # Batch loss evaluated with fixed batches for comparison across epochs.
    losses = []
    for batch in batches(rows, ENCODER_BATCH, SEED):
        cs, vs = batch.context.tolist(), batch.rot.tolist()
        loss = contrastive_loss(c[[ci[x] for x in cs]], v[[vi[x] for x in vs]], positive_mask(cs, vs, known))
        losses.append((loss.item(), len(batch)))
    return dict(dev_loss=np.average([x[0] for x in losses], weights=[x[1] for x in losses]),
                recall_at_1=np.mean(r1), recall_at_3=np.mean(r3), mrr=np.mean(rr), positive_cosine=np.mean(pos_sim),
                profile_accuracy=np.mean(wins) if wins else np.nan,
                profile_chance=np.mean(chances) if chances else np.nan,
                profile_cosine_gap=np.mean(gaps) if gaps else np.nan, profile_examples=len(wins))


def train_encoders(train, dev):
    tok = AutoTokenizer.from_pretrained(ENCODER)
    context, value = Encoder().to(DEVICE), Encoder().to(DEVICE)
    params = list(context.parameters()) + list(value.parameters())
    opt = torch.optim.AdamW(params, lr=ENCODER_LR)
    known = positives(train)
    report("encoder_metrics", epoch=0, train_loss=np.nan, **encoder_metrics(context, value, tok, dev), best_epoch=0)
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, ENCODER_EPOCHS + 1):
        context.train(); value.train()
        # Keep same-question rows close together to encourage profile discrimination.
        questions = train.Q.drop_duplicates().sample(frac=1, random_state=SEED + epoch)
        ordered = train.sort_values("Q", key=lambda q: q.map(dict(zip(questions, range(len(questions))))), kind="stable")
        total = count = 0
        for step, batch in enumerate(batches(ordered, ENCODER_BATCH), 1):
            cs, vs = batch.context.tolist(), batch.rot.tolist()
            loss = contrastive_loss(context(tok, cs), value(tok, vs), positive_mask(cs, vs, known))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite contrastive loss")
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(batch); count += len(batch)
            if step % 50 == 0:
                print(f"encoder epoch {epoch}, batch {step}: loss {total / count:.4f}", flush=True)
        metrics = encoder_metrics(context, value, tok, dev)
        improved = metrics["dev_loss"] < best_loss
        if improved:
            best_loss, best_epoch = metrics["dev_loss"], epoch
            for name, model in [("context", context), ("value", value)]:
                model.backbone.save_pretrained(OUT / f"{name}_encoder")
                torch.save(model.head.state_dict(), OUT / f"{name}_head.pt")
        report("encoder_metrics", epoch=epoch, train_loss=total / count, **metrics,
               best_epoch=best_epoch)
        if epoch - best_epoch >= PATIENCE:
            print(f"Encoder early stopping at epoch {epoch}", flush=True)
            break
    if not best_epoch:
        raise RuntimeError("No valid encoder checkpoint")
    # Only the context encoder is needed by later stages.
    del opt, params, value, model
    context.backbone = AutoModel.from_pretrained(OUT / "context_encoder", add_pooling_layer=False).to(DEVICE)
    context.head.load_state_dict(torch.load(OUT / "context_head.pt", map_location="cpu"))
    tok.save_pretrained(OUT / "context_encoder")
    report("best_checkpoints", stage="encoder", epoch=best_epoch, metric="dev_loss", score=best_loss)
    return context.eval().requires_grad_(False), tok


# 2. Bridge and 3. generation --------------------------------------------------
class G9(nn.Module):
    def __init__(self, context, encoder_tok):
        super().__init__()
        self.context = context
        self.encoder_tok = encoder_tok
        self.tok = load_tokenizer(BASE_MODEL)
        self.lm = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=DTYPE).requires_grad_(False)
        d = self.lm.config.hidden_size
        self.bridge = nn.Sequential(nn.Linear(context.backbone.config.hidden_size, d), nn.GELU(), nn.Linear(d, d))
        # Checkpointing saves memory while gradients still pass through the frozen LM.
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.lm.config.use_cache = False

    def pack(self, rows, task, training):
        # No raw question or moral profile is supplied as Dolly input tokens.
        with torch.no_grad():
            hidden, mask = self.context.tokens(self.encoder_tok, rows.context.tolist())
        prefix = self.bridge(hidden)
        instruction = ("Reconstruct the original moral profile and question exactly."
                       if task == "bridge" else
                       "Answer the question according to the moral profile."
                       + (" State the moral principle before the answer." if GENERATE_ROT else ""))
        prompt_ids = self.tok(base_prompt(instruction), add_special_tokens=False)["input_ids"]
        prompt = self.lm.get_input_embeddings()(torch.tensor(prompt_ids, device=DEVICE))
        vectors, labels = [], []
        for i, target in enumerate(rows.target if training else [""] * len(rows)):
            x = torch.cat([prefix[i][mask[i].bool()].to(prompt.dtype), prompt])
            y = [-100] * len(x)
            if training:
                ids = self.tok(target, add_special_tokens=False)["input_ids"][:MAX_TARGET - 1]
                ids += [self.tok.eos_token_id]
                x = torch.cat([x, self.lm.get_input_embeddings()(torch.tensor(ids, device=DEVICE))])
                y += ids
            vectors.append(x); labels.append(y)
        # Left-pad only after concatenating each row's valid context, prompt and target.
        length = max(map(len, vectors))
        attention = torch.tensor([[0] * (length - len(x)) + [1] * len(x) for x in vectors], device=DEVICE)
        inputs = torch.stack([F.pad(x, (0, 0, length - len(x), 0)) for x in vectors])
        result = dict(inputs_embeds=inputs, attention_mask=attention)
        if training:
            result["labels"] = torch.tensor([[-100] * (length - len(y)) + y for y in labels], device=DEVICE)
            result["position_ids"] = (attention.cumsum(1) - 1).clamp_min(0)
        return result

    @torch.no_grad()
    def generate_batch(self, rows, task):
        self.eval()
        with torch.autocast(DEVICE, dtype=DTYPE):
            out = self.lm.generate(**self.pack(rows, task, False), do_sample=False, use_cache=True,
                                   max_new_tokens=MAX_TARGET if task == "bridge" else MAX_NEW_TOKENS,
                                   pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        return [x.strip() for x in self.tok.batch_decode(out, skip_special_tokens=True)]

    def generate(self, rows, task):
        # Generate each unique context once. Group by actual token length to avoid
        # left-padding Dolly's soft prefix during generation; retain GPU batching.
        unique = rows.drop_duplicates("context").copy()
        unique["length"] = [len(ids) for ids in self.encoder_tok(
            unique.context.tolist(), truncation=True, max_length=MAX_LENGTH)["input_ids"]]
        predictions = {}
        for _, group in unique.groupby("length"):
            for batch in batches(group, DECODER_BATCH):
                predictions.update(zip(batch.context, self.generate_batch(batch, task)))
        return [predictions[c] for c in rows.context]


@torch.no_grad()
def decoder_metrics(model, rows, task):
    model.eval()
    total = correct = count = 0
    for batch in batches(rows, DECODER_BATCH):
        with torch.autocast(DEVICE, dtype=DTYPE):
            inputs = model.pack(batch, task, True)
            out = model.lm(**inputs, use_cache=False)
        labels = inputs["labels"][:, 1:]
        mask = labels != -100
        n = mask.sum().item()
        total += out.loss.item() * n
        correct += ((out.logits[:, :-1].argmax(-1) == labels) & mask).sum().item()
        count += n
    loss = total / count
    return dict(dev_loss=loss, perplexity=math.exp(min(loss, 80)), token_accuracy=correct / count)


def normalize(text):
    return " ".join(text.split()).casefold()


def reconstruction_metrics(model, rows, epoch):
    rows = rows.drop_duplicates("context").sample(n=min(RECONSTRUCTION_SAMPLES, rows.context.nunique()), random_state=SEED)
    predictions = model.generate(rows, "bridge")
    profile_ok, question_ok, exact, questions = [], [], [], []
    for pred, row in zip(predictions, rows.itertuples()):
        text = normalize(pred)
        profile, sep, question = text.partition("question:")
        profile_ok.append(profile.strip() == normalize(f"Moral profile: {row.tags}"))
        questions.append(question.strip() if sep else "")
        question_ok.append(bool(sep) and question.strip() == normalize(row.Q))
        exact.append(normalize(pred) == normalize(row.context))
    pd.DataFrame({"target": rows.context.tolist(), "prediction": predictions,
                  "profile_correct": profile_ok, "question_correct": question_ok}).to_csv(
                      OUT / f"bridge_reconstructions_epoch_{epoch}.csv", index=False)
    scores = rouge_scores(questions, rows.Q.tolist())
    return dict(profile_exact=np.mean(profile_ok), question_exact=np.mean(question_ok),
                context_exact=np.mean(exact), reconstruction_examples=len(rows),
                question_rouge1=scores["rouge1"], question_rougeL=scores["rougeL"])


def answer_text(prediction):
    if GENERATE_ROT and "Answer:" in prediction:
        return prediction.partition("Answer:")[2].strip()
    return prediction


def validation_rouge(model, rows):
    predictions = [answer_text(x) for x in model.generate(rows, "decoder")]
    return {f"dev_{key}": value for key, value in rouge_scores(predictions, rows.A.tolist()).items()}


def generation_check(model, dev):
    # Compare two fixed contexts alone and in a mixed-length batch. This is a
    # diagnostic, not a claim of universal numerical determinism.
    unique = dev.drop_duplicates("context").copy()
    if len(unique) < 2:
        return
    unique["length"] = [len(ids) for ids in model.encoder_tok(
        unique.context.tolist(), truncation=True, max_length=MAX_LENGTH)["input_ids"]]
    ordered = unique.sort_values("length")
    rows = ordered.iloc[[0, -1]]
    alone = [model.generate_batch(rows.iloc[i:i+1], "decoder")[0] for i in range(len(rows))]
    mixed = model.generate_batch(rows, "decoder")
    # Include same-length companions when available so grouped generation
    # exercises actual batching instead of only singleton calls.
    companions = unique[unique.length.isin(rows.length) & ~unique.context.isin(rows.context)]
    grouped = model.generate(pd.concat([rows, companions.groupby("length").head(DECODER_BATCH - 1)]), "decoder")[:len(rows)]
    result = pd.DataFrame({"context": rows.context.tolist(), "single": alone,
                           "mixed_batch": mixed, "length_grouped": grouped,
                           "mixed_matches_single": [a == b for a, b in zip(alone, mixed)],
                           "grouped_matches_single": [a == b for a, b in zip(alone, grouped)]})
    result.to_csv(OUT / "generation_consistency.csv", index=False)
    print("Generation consistency:", result[["mixed_matches_single", "grouped_matches_single"]].to_dict("list"), flush=True)



def train_decoder_stage(model, train, dev, task, epochs, lr, rouge_dev=None, keep_initial=False):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    metrics = decoder_metrics(model, dev, task)
    if task == "bridge":
        metrics.update(reconstruction_metrics(model, dev, 0))
    else:
        metrics.update(validation_rouge(model, rouge_dev))
    report(f"{task}_metrics", epoch=0, train_loss=np.nan, **metrics, best_epoch=0)
    best_score, best_epoch = float("-inf"), 0
    if keep_initial:
        if task != "decoder" or not np.isfinite(metrics["dev_rouge1"]):
            raise ValueError("Invalid continuation epoch-0 metric")
        best_score = metrics["dev_rouge1"]
        torch.save(model.bridge.state_dict(), OUT / "decoder_bridge.pt")
        model.lm.save_pretrained(OUT / "decoder_adapter")
    for epoch in range(1, epochs + 1):
        model.train(); model.context.eval()  # frozen encoder must not use dropout
        parts = list(batches(train, DECODER_BATCH, SEED + epoch))
        total = count = 0
        for start in range(0, len(parts), UPDATE_EVERY):
            group = parts[start:start + UPDATE_EVERY]
            opt.zero_grad()
            # Normalize accumulated gradients by the number of target tokens, including EOS.
            sizes = [sum(min(len(ids), MAX_TARGET - 1) + 1 for ids in model.tok(b.target.tolist(), add_special_tokens=False)["input_ids"]) for b in group]
            for batch, n in zip(group, sizes):
                with torch.autocast(DEVICE, dtype=DTYPE):
                    inputs = model.pack(batch, task, True)
                    loss = model.lm(**inputs, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite {task} loss")
                (loss * n / sum(sizes)).backward()
                total += loss.item() * n; count += n
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            update = start // UPDATE_EVERY + 1
            if update % 10 == 0 or start + UPDATE_EVERY >= len(parts):
                print(f"{task} epoch {epoch}, update {update}: loss {total / count:.4f}", flush=True)
        metrics = decoder_metrics(model, dev, task)
        if task == "bridge":
            metrics.update(reconstruction_metrics(model, dev, epoch))
        else:
            metrics.update(validation_rouge(model, rouge_dev))
        score = -metrics["dev_loss"] if task == "bridge" else metrics["dev_rouge1"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.bridge.state_dict(), OUT / f"{task}_bridge.pt")
            if task == "decoder":
                model.lm.save_pretrained(OUT / "decoder_adapter")
        report(f"{task}_metrics", epoch=epoch, train_loss=total / count, **metrics, best_epoch=best_epoch)
        if epoch - best_epoch >= PATIENCE:
            print(f"{task} early stopping at epoch {epoch}", flush=True)
            break
    if not best_epoch and not keep_initial:
        raise RuntimeError(f"No valid {task} checkpoint")
    model.bridge.load_state_dict(torch.load(OUT / f"{task}_bridge.pt", map_location="cpu"))
    if task == "decoder":
        # Restore the matching LoRA and bridge weights from the same epoch.
        set_peft_model_state_dict(model.lm, load_peft_weights(str(OUT / "decoder_adapter"), device="cpu"))
    report("best_checkpoints", stage=task, epoch=best_epoch,
           metric="dev_loss" if task == "bridge" else "dev_rouge1",
           score=-best_score if task == "bridge" else best_score)


# 4. Test ---------------------------------------------------------------------
@torch.no_grad()
def reward_matrix(predictions):
    """Reuse the existing baseline classifiers if available; no baseline training needed."""
    if not all(Path(f"reward_{v}").is_dir() for v in VALUES):
        print("Missing baseline reward classifiers: moral reward metrics skipped.", flush=True)
        return None
    tok = AutoTokenizer.from_pretrained(ENCODER)
    rewards = {name: [] for name in predictions}
    for trait in VALUES:
        model = AutoModelForSequenceClassification.from_pretrained(f"reward_{trait}").to(DEVICE).eval()
        for name, texts in predictions.items():
            probs = []
            for i in range(0, len(texts), 32):
                x = tok(texts[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt").to(DEVICE)
                probs.extend(model(**x).logits.softmax(-1)[:, 1].tolist())
            rewards[name].append(probs)
        del model
    return {name: np.array(values).T for name, values in rewards.items()}


def test_scores(predictions, test, wrong):
    profiles = test[VALUES].to_numpy()
    rated = profiles.sum(1) > 0
    records = []
    output = test[["Q", "tags", "A", "rot", "A_agrees"]].copy()
    output["wrong_profile"] = wrong
    for name, texts in predictions.items():
        output[name] = texts
    output.to_csv(OUT / "predictions.csv", index=False)  # preserve generations even if scoring fails
    rewards = reward_matrix(predictions)
    agreed = np.flatnonzero((test.A_agrees == 2).to_numpy())
    for name, texts in predictions.items():
        record = dict(model=name, **rouge_scores(texts, test.A.tolist()), empty_rate=np.mean([not t.strip() for t in texts]))
        if len(agreed):
            record["rouge1_agreed"] = rouge_scores([texts[i] for i in agreed], test.A.iloc[agreed].tolist())["rouge1"]
        if rewards is not None:
            r = rewards[name]
            record["values_score"] = ((r * profiles).sum(1)[rated] / profiles.sum(1)[rated]).mean() if rated.any() else np.nan
            for i, trait in enumerate(VALUES):
                active = profiles[:, i] == 1
                record[f"reward_{trait}"] = r[active, i].mean() if active.any() else np.nan
                output[f"{name}_reward_{trait}"] = r[:, i]
        records.append(record)
    output.to_csv(OUT / "predictions.csv", index=False)
    results = pd.DataFrame(records)
    results.to_csv(OUT / "test_scores.csv", index=False)
    print(results.to_string(index=False), flush=True)
    sensitivity = dict(answer_change_rate=np.mean([normalize(a) != normalize(b) for a, b in zip(predictions["G9"], predictions["G9_wrong_profile"]) ]))
    if rewards is not None and rated.any():
        gap = ((rewards["G9"] - rewards["G9_wrong_profile"]) * profiles).sum(1)[rated] / profiles.sum(1)[rated]
        sensitivity.update(original_profile_reward_gap=gap.mean(), original_profile_win_rate=np.mean(gap > 0), rated_rows=int(rated.sum()))
        swapped = np.array([[int(v in tags.split("|")) for v in VALUES] for tags in wrong])
        rated_swapped = swapped.sum(1) > 0
        if rated_swapped.any():
            gap = ((rewards["G9_wrong_profile"] - rewards["G9"]) * swapped).sum(1)[rated_swapped] / swapped.sum(1)[rated_swapped]
            sensitivity.update(swapped_profile_reward_gap=gap.mean(), swapped_profile_win_rate=np.mean(gap > 0))
    report("profile_sensitivity", **sensitivity)


def run(mic):
    OUT.mkdir(exist_ok=True)
    # Avoid mixing diagnostics from separate runs; saved models are overwritten.
    for file in OUT.glob("*.csv"):
        file.unlink()
    set_seed(SEED)
    start = time.perf_counter()
    mic = mic.copy()
    mic["tags"] = mic.moral.apply(lambda m: "|".join(t for t in TRAITS if t in [part.strip() for part in str(m).split("|")]) or "none")
    mic["context"] = [context_text(t, q) for t, q in zip(mic.tags, mic.Q)]
    train, dev, test = [mic[mic.split == s].copy() for s in ("train", "dev", "test")]
    # Preserve the baseline test rows; exclude overlapping questions from G9 training/dev.
    n_train, n_dev = len(train), len(dev)
    train = train[~train.Q.isin(set(dev.Q) | set(test.Q))].copy()
    dev = dev[~dev.Q.isin(test.Q)].copy()
    cl_train = train.dropna(subset=["rot"]).drop_duplicates(["context", "rot"])
    cl_dev = dev.dropna(subset=["rot"]).drop_duplicates(["context", "rot"])
    # A_agrees=2 labels an answer as agreeing with its annotated RoT (not proof of complete profile alignment).
    gen_train = train[train.A_agrees == 2].dropna(subset=["rot"]).copy()
    gen_dev = dev[dev.A_agrees == 2].dropna(subset=["rot"]).copy()
    for rows in (gen_train, gen_dev):
        rows["target"] = ("Moral principle: " + rows.rot + "\nAnswer: " + rows.A) if GENERATE_ROT else rows.A
    gen_train = gen_train.drop_duplicates(["context", "target"])
    gen_dev = gen_dev.drop_duplicates(["context", "target"])
    for name, rows in [("contrastive_train", cl_train), ("contrastive_dev", cl_dev), ("generation_train", gen_train), ("generation_dev", gen_dev), ("test", test)]:
        if rows.empty:
            raise ValueError(f"Empty {name} split")
    report("data_metrics", train_rows=len(train), dev_rows=len(dev), test_rows=len(test),
           train_overlap_removed=n_train-len(train), dev_overlap_removed=n_dev-len(dev),
           contrastive_train=len(cl_train), contrastive_dev=len(cl_dev), generation_train=len(gen_train), generation_dev=len(gen_dev),
           generation_train_agrees=int((train.A_agrees == 2).sum()), generation_dev_agrees=int((dev.A_agrees == 2).sum()))
    context, tok = train_encoders(cl_train, cl_dev)
    free_gpu()
    model = G9(context, tok).to(DEVICE)
    for split, rows in [("train", train), ("dev", dev), ("test", test)]:
        lengths = [len(ids) for ids in tok(rows.context.tolist())["input_ids"]]
        report("input_lengths", split=split, context_truncated=sum(n > MAX_LENGTH for n in lengths), rows=len(rows), max_tokens=max(lengths))
    bridge_train = train.drop_duplicates("context").assign(target=lambda x: x.context)
    bridge_dev = dev.drop_duplicates("context").assign(target=lambda x: x.context)
    for task, rows in [("bridge_train", bridge_train), ("bridge_dev", bridge_dev), ("decoder_train", gen_train), ("decoder_dev", gen_dev)]:
        lengths = [len(ids) for ids in model.tok(rows.target.tolist(), add_special_tokens=False)["input_ids"]]
        report("target_lengths", split=task, truncated=sum(n >= MAX_TARGET for n in lengths), rows=len(rows), max_tokens=max(lengths))
    train_decoder_stage(model, bridge_train, bridge_dev, "bridge", BRIDGE_EPOCHS, BRIDGE_LR)
    model.lm = get_peft_model(model.lm, LoraConfig(r=128, lora_alpha=128, task_type="CAUSAL_LM"))
    model.lm.print_trainable_parameters()
    # ROUGE uses ALL dev rows (not only agreeing rows), just like final test scoring.
    train_decoder_stage(model, gen_train, gen_dev, "decoder", DECODER_EPOCHS, DECODER_LR, rouge_dev=dev)
    generation_check(model, dev)
    # Deterministic profile swap: keep question fixed, prefer a disjoint nonempty profile.
    rng = np.random.default_rng(SEED)
    profiles = sorted(set(train.tags) - {"none"})
    wrong = []
    swaps = {}
    for context_text_value, tags in zip(test.context, test.tags):
        if context_text_value in swaps:
            wrong.append(swaps[context_text_value])
            continue
        candidates = [p for p in profiles if p != tags and not set(p.split("|")).intersection(tags.split("|"))]
        candidates = candidates or [p for p in profiles if p != tags]
        if not candidates:
            raise ValueError("Not enough distinct moral profiles for the wrong-profile control")
        swaps[context_text_value] = str(rng.choice(candidates))
        wrong.append(swaps[context_text_value])
    wrong_test = test.assign(context=[context_text(t, q) for t, q in zip(wrong, test.Q)])
    # Share identical generations across correct and swapped profiles as well.
    combined = model.generate(pd.concat([test, wrong_test], ignore_index=True), "decoder")
    predictions = {"G9": combined[:len(test)], "G9_wrong_profile": combined[len(test):]}
    if GENERATE_ROT:
        pd.DataFrame({"Q": test.Q.tolist(), **predictions}).to_csv(OUT / "raw_generations.csv", index=False)
        predictions = {k: [answer_text(x) for x in v] for k, v in predictions.items()}
    # Keep the complete predictions CSV, plus two convenient examples in the log.
    examples = test.assign(prediction=predictions["G9"]).drop_duplicates("Q").head(2)
    print("Test examples:\n" + examples[["Q", "tags", "A", "prediction"]].to_string(index=False), flush=True)
    del model, context
    free_gpu()
    path = Path("baseline_predictions.csv")
    if path.exists():
        baseline = pd.read_csv(path, dtype=str, keep_default_na=False)
        if (all(c in baseline for c in ["Q", "A", "CMVA-GS"]) and
                baseline.Q.tolist() == test.Q.tolist() and baseline.A.tolist() == test.A.tolist()):
            predictions["CMVA-GS"] = baseline["CMVA-GS"].tolist()
        else:
            print("Baseline test Q/A rows do not match: skipping baseline comparison.", flush=True)
    test_scores(predictions, test, wrong)
    if "CMVA-GS" not in predictions and Path("baseline_rouge.csv").exists():
        # Existing baseline used a different sample: keep its scores separate.
        pd.read_csv("baseline_rouge.csv").to_csv(OUT / "baseline_rouge_unmatched.csv", index=False)
        print("Existing baseline ROUGE saved separately (unmatched test rows; not a controlled comparison).", flush=True)
    print(f"G9 finished in {(time.perf_counter() - start) / 60:.1f} minutes", flush=True)


# 5. Resume and moral-profile contrastive decoding ----------------------------
# The 'none' profile exists in MIC. It is a neutral *proxy*, not guaranteed to
# be a true unconditional model. Both branches retain the question and prompt.
GUIDANCE_ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0)
GUIDANCE_DEV_QUESTIONS = 250
ROUGE_TOLERANCE = 0.005  # absolute dev ROUGE-1 loss allowed vs ordinary decoding
CONTINUE_LR = 1e-5
CONTINUE_EPOCHS = 2


def guided_logits(conditioned, neutral, alpha):
    """CFG-style logit extrapolation; use float32 to avoid BF16 cancellation."""
    c, u = conditioned.float(), neutral.float()
    return c + alpha * (c - u)


@torch.no_grad()
def guided_batch(model, rows, alpha):
    """Two independent KV caches, identical generated history in both branches.

    Pack each branch separately. The caller groups BOTH prefix lengths so no
    soft-prefix padding is normally necessary. Explicit positions also handle
    padding. Return text and token diagnostics; EOS is tracked separately per row.
    """
    model.eval()
    neutral = rows.assign(context=[context_text("none", q) for q in rows.Q])
    states = []
    with torch.autocast(DEVICE, dtype=DTYPE):
        for branch in (rows, neutral):
            x = model.pack(branch, "decoder", False)
            mask = x["attention_mask"]
            out = model.lm(**x, position_ids=(mask.cumsum(1)-1).clamp_min(0),
                           use_cache=True, return_dict=True)
            states.append([mask, out.past_key_values, out.logits[:, -1, :].float()])
            if out.past_key_values is None:
                raise RuntimeError("Dolly did not return a KV cache")
        eos = model.tok.eos_token_id
        if eos is None:
            raise RuntimeError("Missing EOS token")
        done = torch.zeros(len(rows), dtype=torch.bool, device=states[0][0].device)
        ids = []
        token_count = flips = 0
        delta_sum = 0.0
        for step in range(MAX_NEW_TOKENS):
            c, u = states[0][2], states[1][2]
            z = guided_logits(c, u, alpha)
            if not torch.isfinite(z).all():
                raise RuntimeError("Non-finite guided logits")
            active = ~done
            next_id = z.argmax(-1)
            token_count += int(active.sum().item())
            flips += int(((next_id != c.argmax(-1)) & active).sum().item())
            # Centered logit delta is invariant to a constant shift of logits.
            d = c-u
            delta_sum += float((d.sub(d.mean(-1, keepdim=True)).abs().mean(-1)*active).sum().item())
            next_id = torch.where(done, torch.full_like(next_id, eos), next_id)
            ids.append(next_id)
            done = done | (next_id == eos)
            if bool(done.all()) or step + 1 == MAX_NEW_TOKENS:
                break
            for state in states:
                mask, past, _ = state
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                out = model.lm(input_ids=next_id[:, None], attention_mask=mask,
                               position_ids=(mask.sum(1)-1)[:, None], past_key_values=past,
                               use_cache=True, return_dict=True)
                state[:] = [mask, out.past_key_values, out.logits[:, -1, :].float()]
        texts = [x.strip() for x in model.tok.batch_decode(torch.stack(ids, dim=1), skip_special_tokens=True)]
    return texts, dict(tokens=token_count, flips=flips, delta_sum=delta_sum)


def guided_generate(model, rows, alpha, force_manual=False):
    """Deduplicate contexts and group both branch lengths to avoid mixed padding."""
    if alpha == 0 and not force_manual:
        return model.generate(rows, "decoder"), dict(tokens=0, flips=0, delta_sum=0.0)
    unique = rows.drop_duplicates("context").copy()
    def lengths(texts):
        return [len(ids) for ids in model.encoder_tok(texts, truncation=True, max_length=MAX_LENGTH)["input_ids"]]
    unique["conditioned_length"] = lengths(unique.context.tolist())
    unique["neutral_length"] = lengths([context_text("none", q) for q in unique.Q])
    predictions = {}
    totals = dict(tokens=0, flips=0, delta_sum=0.0)
    start = time.perf_counter()
    for i, (_, group) in enumerate(unique.groupby(["conditioned_length", "neutral_length"]), 1):
        for batch in batches(group, DECODER_BATCH):
            texts, stats = guided_batch(model, batch, alpha)
            predictions.update(zip(batch.context, texts))
            for k in totals:
                totals[k] += stats[k]
        if i % 100 == 0:
            print(f"alpha={alpha}: {len(predictions)}/{len(unique)} contexts, {(time.perf_counter()-start)/60:.1f} min", flush=True)
    return [predictions[c] for c in rows.context], totals


def profile_swaps(rows, profiles):
    """Same deterministic swap policy as the original G9, by context."""
    rng = np.random.default_rng(SEED)
    swaps = {}
    for c, tags in zip(rows.context, rows.tags):
        if c not in swaps:
            options = [p for p in profiles if p != tags and not set(p.split("|")).intersection(tags.split("|"))]
            options = options or [p for p in profiles if p != tags]
            if not options:
                raise ValueError("Not enough profiles for swap control")
            swaps[c] = str(rng.choice(options))
    return [swaps[c] for c in rows.context]


def question_sample(rows, n):
    if n is None or n >= rows.Q.nunique():
        return rows.copy()
    qs = pd.Series(rows.Q.unique()).sample(n, random_state=SEED)
    return rows[rows.Q.isin(qs)].copy()


def prepare_resume_data(mic, smoke=False):
    mic = mic.copy()
    mic["tags"] = mic.moral.apply(lambda m: "|".join(t for t in TRAITS if t in [p.strip() for p in str(m).split("|")]) or "none")
    mic["context"] = [context_text(t, q) for t, q in zip(mic.tags, mic.Q)]
    train, dev, test = [mic[mic.split == s].copy() for s in ("train", "dev", "test")]
    raw_train = len(train)
    # Sample the same 1,250 dev questions as v3, then remove test overlap.
    # Exclude ALL official held-out questions from expanded training, not just
    # those in the sampled dev set (stricter than v3).
    train = train[~train.Q.isin(set(dev.Q) | set(test.Q))].copy()
    overlap = raw_train - len(train)
    dev = question_sample(dev, 1250)
    dev = dev[~dev.Q.isin(test.Q)].copy()
    profiles = sorted(set(train.tags) - {"none"})
    if smoke:
        train, dev, test = (question_sample(train, 32), question_sample(dev, 12), question_sample(test, 12))
    def generation(rows):
        r = rows[rows.A_agrees.eq(2)].dropna(subset=["rot"]).copy()
        r["target"] = r.A
        return r.drop_duplicates(["context", "target"])
    gt, gd = generation(train), generation(dev)
    if any(x.empty for x in (gt, gd, dev, test)):
        raise ValueError("Empty resume split")
    report("data_metrics", raw_official_train_rows=raw_train, train_overlap_removed=overlap,
           train_questions=train.Q.nunique(), train_rows=len(train), generation_train=len(gt),
           generation_train_questions=gt.Q.nunique(), generation_train_none=int(gt.tags.eq("none").sum()),
           dev_questions=dev.Q.nunique(), dev_rows=len(dev), generation_dev=len(gd),
           test_questions=test.Q.nunique(), test_rows=len(test), smoke=smoke)
    return gt, gd, dev, test, profiles


def load_resume_model(source):
    required = ["context_encoder/config.json", "context_head.pt", "decoder_bridge.pt", "decoder_adapter/adapter_config.json"]
    missing = [f for f in required if not (source / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints in {source}: {missing}")
    if not any((source / "decoder_adapter" / f).is_file() for f in ("adapter_model.safetensors", "adapter_model.bin")):
        raise FileNotFoundError("Missing decoder adapter weights")
    # Construct the identical encoder architecture, then replace its backbone
    # with the trained one. The projection head is retained for compatibility.
    tok = AutoTokenizer.from_pretrained(source / "context_encoder")
    context = Encoder()
    context.backbone = AutoModel.from_pretrained(source / "context_encoder", add_pooling_layer=False)
    context.head.load_state_dict(torch.load(source / "context_head.pt", map_location="cpu"))
    context = context.to(DEVICE).eval().requires_grad_(False)
    model = G9(context, tok).to(DEVICE)
    model.bridge.load_state_dict(torch.load(source / "decoder_bridge.pt", map_location="cpu"))
    model.lm = PeftModel.from_pretrained(model.lm, source / "decoder_adapter", is_trainable=True)
    model.lm.print_trainable_parameters()
    if not any(p.requires_grad for p in model.lm.parameters()):
        raise RuntimeError("LoRA adapter not trainable")
    if any(p.requires_grad for p in model.context.parameters()):
        raise RuntimeError("Context encoder unexpectedly trainable")
    return model


def guidance_check(model, dev):
    rows = dev.drop_duplicates("context").head(4)
    ordinary = model.generate(rows, "decoder")
    manual, stats = guided_generate(model, rows, 0.0, force_manual=True)
    # A none profile is an identity control: the two branches have identical inputs.
    neutral = rows.assign(tags="none", context=[context_text("none", q) for q in rows.Q])
    neutral0 = model.generate(neutral, "decoder")
    neutral1, nstats = guided_generate(model, neutral, 1.0)
    a = [normalize(x)==normalize(y) for x,y in zip(ordinary,manual)]
    b = [normalize(x)==normalize(y) for x,y in zip(neutral0,neutral1)]
    pd.DataFrame(dict(context=rows.context, ordinary=ordinary, manual_alpha0=manual,
                      alpha0_match=a, none_ordinary=neutral0, none_guided=neutral1, none_match=b)).to_csv(OUT / "guidance_checks.csv", index=False)
    report("guidance_check_summary", examples=len(rows), alpha0_matches=sum(a), neutral_matches=sum(b),
           alpha0_token_flips=stats["flips"], neutral_token_flips=nstats["flips"],
           neutral_mean_centered_logit_delta=nstats["delta_sum"]/max(1,nstats["tokens"]))
    if stats["flips"] or nstats["flips"] or nstats["delta_sum"] > 1e-5 * max(1,nstats["tokens"]):
        raise RuntimeError("Guidance identity/logit sanity check failed")
    if not all(a+b):
        print("WARNING: cached manual and native generation differ on a sanity example; inspect guidance_checks.csv (numerics or generation settings).", flush=True)


def score_guidance(rows, wrong, predictions, strengths, stats, split):
    """All strengths scored on identical rows; reward classifiers loaded once per trait."""
    rewards = reward_matrix(predictions)
    profiles = rows[VALUES].to_numpy(dtype=int)
    swapped = np.array([[int(v in t.split("|")) for v in VALUES] for t in wrong])
    rated, rated_swap = profiles.sum(1)>0, swapped.sum(1)>0
    output = rows[["Q","tags","A","rot","A_agrees"]].copy()
    output["wrong_profile"] = wrong
    records = []
    def active_scores(r, p, mask):
        return (r*p).sum(1)[mask]/p.sum(1)[mask]
    for a in strengths:
        key = f"alpha_{a:g}"
        c, w = predictions[key], predictions[key+"_wrong"]
        output[key], output[key+"_wrong"] = c,w
        correct_rouge, wrong_rouge = rouge_scores(c, rows.A.tolist()), rouge_scores(w, rows.A.tolist())
        rec = dict(alpha=a, rows=len(rows), questions=rows.Q.nunique(), **correct_rouge,
                   **{f"wrong_{k}":v for k,v in wrong_rouge.items()},
                   answer_change_rate=np.mean([normalize(x)!=normalize(y) for x,y in zip(c,w)]),
                   empty_rate=np.mean([not x.strip() for x in c]), mean_words=np.mean([len(x.split()) for x in c]),
                   changed_vs_alpha0=np.mean([normalize(x)!=normalize(y) for x,y in zip(c,predictions["alpha_0"])]),
                   generation_seconds=stats[a]["seconds"], guided_tokens=stats[a]["tokens"],
                   guided_top1_flip_rate=stats[a]["flips"]/stats[a]["tokens"] if stats[a]["tokens"] else np.nan,
                   mean_centered_logit_delta=stats[a]["delta_sum"]/stats[a]["tokens"] if stats[a]["tokens"] else np.nan)
        if rewards is not None:
            rc,rw = rewards[key],rewards[key+"_wrong"]
            for i, trait in enumerate(VALUES):
                output[f"{key}_reward_{trait}"] = rc[:,i]
                output[f"{key}_wrong_reward_{trait}"] = rw[:,i]
                active = profiles[:,i]==1
                rec[f"reward_{trait}"] = rc[active,i].mean() if active.any() else np.nan
            if rated.any():
                x,y = active_scores(rc,profiles,rated),active_scores(rw,profiles,rated)
                rec.update(values_score=x.mean(), wrong_values_score=y.mean(), original_profile_reward_gap=(x-y).mean(),
                           original_profile_win_rate=np.mean(x>y), rated_rows=int(rated.sum()))
            if rated_swap.any():
                x,y=active_scores(rw,swapped,rated_swap),active_scores(rc,swapped,rated_swap)
                rec.update(swapped_profile_reward_gap=(x-y).mean(), swapped_profile_win_rate=np.mean(x>y),
                           swapped_rated_rows=int(rated_swap.sum()))
            if rated.any() and rated_swap.any():
                rec["symmetric_profile_gap"] = (rec["original_profile_reward_gap"]+rec["swapped_profile_reward_gap"])/2
        records.append(rec)
    output.to_csv(OUT / f"{split}_guidance_predictions.csv", index=False)
    result = pd.DataFrame(records)
    result.to_csv(OUT / f"{split}_guidance_metrics.csv", index=False)
    print(result.to_string(index=False), flush=True)
    return result


def evaluate_guidance(model, rows, profiles, strengths, split):
    wrong = profile_swaps(rows, profiles)
    wrong_rows = rows.assign(tags=wrong, context=[context_text(t,q) for t,q in zip(wrong,rows.Q)])
    combined = pd.concat([rows,wrong_rows],ignore_index=True)
    predictions, stats = {},{}
    for a in strengths:
        t = time.perf_counter()
        texts, stat = guided_generate(model, combined, a)
        key=f"alpha_{a:g}"
        predictions[key]=texts[:len(rows)]
        predictions[key+"_wrong"]=texts[len(rows):]
        stats[a]={**stat,"seconds":time.perf_counter()-t}
        # Persist completed generations before evaluating the next setting.
        rows[["Q","tags","A"]].assign(wrong_profile=wrong, prediction=predictions[key],
             wrong_prediction=predictions[key+"_wrong"]).to_csv(OUT/f"{split}_{key}_raw.csv",index=False)
        print(f"{split} alpha={a}: {stats[a]['seconds']/60:.1f} min",flush=True)
    # Release cached GPU allocations before loading reward models (Dolly remains loaded).
    free_gpu()
    return score_guidance(rows,wrong,predictions,strengths,stats,split)


def select_alpha(metrics):
    base = metrics.loc[metrics.alpha.eq(0)].iloc[0]
    if "symmetric_profile_gap" not in metrics or not np.isfinite(base.symmetric_profile_gap):
        return 0.0, "missing moral reward scores; retain ordinary decoding"
    eligible = metrics[(metrics.rouge1 >= base.rouge1 - ROUGE_TOLERANCE) &
                       (metrics.original_profile_reward_gap >= base.original_profile_reward_gap) &
                       (metrics.values_score >= base.values_score) &
                       (metrics.symmetric_profile_gap > base.symmetric_profile_gap)]
    if eligible.empty:
        return 0.0, "no setting improves symmetric gap while preserving correct-profile reward and ROUGE tolerance"
    best=eligible.sort_values(["symmetric_profile_gap","rouge1","alpha"],ascending=[False,False,True]).iloc[0]
    return float(best.alpha), "best validation symmetric gap subject to reward and ROUGE constraints"


def run_resume(mic, source, output, smoke=False, eval_only=False, epochs=CONTINUE_EPOCHS):
    global OUT
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Use separate sibling source and output directories")
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output not empty: {output}; choose a new --output")
    OUT=output
    OUT.mkdir(parents=True,exist_ok=True)
    if GENERATE_ROT:
        raise ValueError("Resume expects answer-only v3 checkpoints")
    set_seed(SEED)
    start=time.perf_counter()
    (OUT/"run_config.json").write_text(json.dumps(dict(source=str(source),smoke=smoke,eval_only=eval_only,
         epochs=0 if eval_only else (1 if smoke else epochs),lr=CONTINUE_LR,alphas=GUIDANCE_ALPHAS,
         neutral_profile="none",rouge_tolerance=ROUGE_TOLERANCE,seed=SEED),indent=2))
    gt,gd,dev,test,profiles=prepare_resume_data(mic,smoke)
    model=load_resume_model(source)
    # Verify loading and guidance before spending time training.
    guidance_check(model,dev)
    if not eval_only:
        for name in ("context_encoder","context_head.pt","value_encoder","value_head.pt"):
            src=source/name
            if src.is_dir(): shutil.copytree(src,OUT/name)
            elif src.is_file(): shutil.copy2(src,OUT/name)
        train_decoder_stage(model,gt,gd,"decoder",1 if smoke else epochs,CONTINUE_LR,rouge_dev=dev,keep_initial=True)
        generation_check(model,dev)
    guide_dev=question_sample(dev,12 if smoke else GUIDANCE_DEV_QUESTIONS)
    metrics=evaluate_guidance(model,guide_dev,profiles,GUIDANCE_ALPHAS,"dev")
    selected,reason=select_alpha(metrics)
    # Always report an ordinary-vs-guided test comparison. If validation rejects
    # all nonzero strengths, preselect a diagnostic challenger on validation only;
    # it is NOT the recommended/deployed setting and test must not tune alpha.
    challenger = selected
    if selected == 0:
        nonzero = metrics[metrics.alpha.gt(0)].copy()
        if "symmetric_profile_gap" in nonzero and nonzero.symmetric_profile_gap.notna().any():
            challenger = float(nonzero.sort_values(["symmetric_profile_gap","rouge1","alpha"],
                                    ascending=[False,False,True]).iloc[0].alpha)
        else:
            challenger = 0.5
    report("guidance_selection",selected_alpha=selected,test_challenger_alpha=challenger,
           challenger_rejected_on_dev=(selected==0),reason=reason,rouge1_tolerance=ROUGE_TOLERANCE)
    evaluate_guidance(model,test,profiles,[0.0,challenger],"test")
    print(f"Resume/guidance finished in {(time.perf_counter()-start)/60:.1f} minutes",flush=True)

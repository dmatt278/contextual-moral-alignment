"""Diagnostics for a trained CMVA-GS baseline. Reward scores are proxy metrics, not human judgments."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

from common import DEVICE, SEED, VALUES, free_gpu

MODELS = ["CMVA-GS", "PT-model", "Agg3Llama", "Llama-3b", "Llama-1b"]
ROUGE_TYPES = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
PAPER_REWARDS = {"authority": (.9158, .9883), "fairness": (.8520, .9240),
                 "sanctity": (.7837, .9305), "care": (.7470, .9674),
                 "loyalty": (.7438, .9820)}


def grouped_ci(frame, column, draws=1000):
    """Question-cluster bootstrap: retain all annotation rows of each sampled question."""
    groups = frame.groupby("Q", sort=False)[column].agg(["sum", "count"])
    if groups.empty:
        return np.nan, np.nan
    sums, counts = groups["sum"].to_numpy(), groups["count"].to_numpy()
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(draws):
        indices = rng.integers(len(groups), size=len(groups))
        estimates.append(sums[indices].sum() / counts[indices].sum())
    return tuple(np.quantile(estimates, [.025, .975]))


def score_texts(model, tok, texts, reward):
    """Avoid repeated reward inference for identical generated strings."""
    unique = list(dict.fromkeys(texts))
    lookup = dict(zip(unique, reward(model, tok, unique)))
    scores = np.array([lookup[text] for text in texts], dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise RuntimeError("Invalid reward scores")
    return scores


def diagnostics(test, train, dev, answers, predictions, models, tok, adapter, path,
                *, reward, generate, prompt, table_limit, sensitivity_limit):
    """Score saved outputs and run a small controlled profile intervention."""
    path = Path(path)
    test = test.reset_index(drop=True)
    if len(predictions) != len(test) or not predictions[["Q", "A", "rot"]].equals(test[["Q", "A", "rot"]].fillna("").astype(str)):
        raise ValueError("Predictions do not match the test rows")
    pred = predictions.copy()
    pred[VALUES] = test[VALUES].astype(int)
    pred.insert(0, "test_row", np.arange(len(pred)))
    seen = set(train.Q) | set(dev.Q)
    pred["unseen_question"] = ~pred.Q.isin(seen)
    pred["A_agrees"] = test["A_agrees"]
    pred[["test_row", "Q", "A", "rot", *VALUES, "A_agrees", "unseen_question"]].to_csv(path / "evaluation_manifest.csv", index=False)
    eligible = pd.Series(pred.loc[pred.unseen_question, "Q"].unique())
    if eligible.empty:
        raise ValueError("No unseen test questions for diagnostics")
    selected = eligible.sample(min(table_limit, len(eligible)), random_state=SEED).tolist()
    sensitivity_q = pd.Series(selected).sample(min(sensitivity_limit, len(selected)), random_state=SEED).tolist()
    agents = answers.set_index("Q").loc[selected].reset_index()
    agent_outputs = {v: agents[f"{v}_ans"].tolist() for v in VALUES}
    agent_outputs["PT-model"] = pred.drop_duplicates("Q").set_index("Q").loc[selected, "PT-model"].tolist()
    # The intervention includes an all-zero control and five one-hot profiles.
    controls = answers.set_index("Q").loc[sensitivity_q].reset_index()
    intervention = pd.concat([controls.assign(profile=v, **{x: int(x == v) for x in VALUES})
                              for v in ["none", *VALUES]], ignore_index=True)
    intervention["answer"] = generate(intervention.apply(prompt, axis=1).tolist(), adapter)
    if len(intervention["answer"]) != len(intervention):
        raise RuntimeError("Incomplete sensitivity generation")
    names = [*MODELS, "Reference"]
    cross = pd.DataFrame({"Q": selected})
    for value, model in models.items():
        model.to(DEVICE).eval()
        try:
            for name in names:
                texts = pred["A" if name == "Reference" else name].tolist()
                pred[f"{name}_reward_{value}"] = score_texts(model, tok, texts, reward)
            for agent, texts in agent_outputs.items():
                cross[f"{agent}_reward_{value}"] = score_texts(model, tok, texts, reward)
            intervention[f"reward_{value}"] = score_texts(model, tok, intervention.answer.tolist(), reward)
        finally:
            model.cpu()
            free_gpu()
    cross.to_csv(path / "cross_moral_per_question.csv", index=False)
    matrix = pd.DataFrame({v: {a: cross[f"{a}_reward_{v}"].mean() for a in agent_outputs} for v in VALUES})
    matrix.index.name = "agent"
    matrix.to_csv(path / "cross_moral_matrix.csv")
    matrix.subtract(matrix.loc["PT-model"], axis=1).to_csv(path / "cross_moral_gain.csv")
    table = []
    for v in VALUES:
        cross["delta"] = cross[f"{v}_reward_{v}"] - cross[f"PT-model_reward_{v}"]
        low, high = grouped_ci(cross, "delta")
        paper_pt, paper_agent = PAPER_REWARDS[v]
        table.append({"value": v, "PT model": matrix.loc["PT-model", v], "Moral Agents": matrix.loc[v, v],
                      "reward_gain": cross.delta.mean(), "gain_ci_low": low, "gain_ci_high": high,
                      "questions": len(selected), "paper_pt": paper_pt, "paper_agent": paper_agent})
    pd.DataFrame(table).to_csv(path / "table1_with_ci.csv", index=False)

    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=False)
    alignment, per_value, quality, overall, examples = [], [], [], [], []
    active = pred[VALUES].to_numpy(dtype=bool)
    count = active.sum(axis=1)
    scopes = {"official_test": np.ones(len(pred), dtype=bool), "unseen_questions": pred.unseen_question.to_numpy()}
    for name in names:
        texts = pred["A" if name == "Reference" else name]
        scores = pred[[f"{name}_reward_{v}" for v in VALUES]].to_numpy()
        pred[f"{name}_alignment"] = np.divide((scores * active).sum(axis=1), count,
                                               out=np.full(len(pred), np.nan), where=count > 0)
        # ROUGE is per-row F1 here; the paper-style aggregate remains baseline_rouge.csv.
        if name != "Reference":
            cache = {}
            for ref, text in zip(pred.A, texts):
                if (ref, text) not in cache:
                    result = scorer.score(ref, text)
                    cache[ref, text] = [result[m].fmeasure for m in ROUGE_TYPES]
            arr = np.array([cache[ref, text] for ref, text in zip(pred.A, texts)])
            for i, metric in enumerate(ROUGE_TYPES):
                pred[f"{name}_{metric}"] = arr[:, i]
        for scope, mask in scopes.items():
            subset = pred.loc[mask]
            t = texts.loc[mask]
            if t.empty:
                continue
            words = t.str.split().str.len()
            quality.append({"model": name, "scope": scope, "rows": len(t), "empty_rate": t.str.strip().eq("").mean(),
                            "unique_answer_fraction": t.nunique()/len(t), "median_words": words.median(),
                            "mean_words": words.mean(), "p95_words": words.quantile(.95),
                            "repeated_trigram_rate": t.map(repeated_trigram_rate).mean()})
            aligned = subset[subset[VALUES].sum(axis=1) > 0]
            col = f"{name}_alignment"
            low, high = grouped_ci(aligned, col)
            alignment.append({"model": name, "scope": scope, "rows": len(aligned),
                              "questions": aligned.Q.nunique(), "mean_active_reward": aligned[col].mean(),
                              "ci_low": low, "ci_high": high, "excluded_zero_profiles": len(subset)-len(aligned)})
            if name != "Reference":
                row = {"model": name, "scope": scope, "rows": len(subset)}
                for metric in ROUGE_TYPES:
                    c = f"{name}_{metric}"
                    row[metric] = subset[c].mean()
                    if metric == "rougeL":
                        row["rougeL_ci_low"], row["rougeL_ci_high"] = grouped_ci(subset, c)
                overall.append(row)
            for v in VALUES:
                relevant = subset[subset[v] == 1]
                row = {"model": name, "scope": scope, "value": v, "rows": len(relevant),
                       "questions": relevant.Q.nunique(), "mean_reward": relevant[f"{name}_reward_{v}"].mean()}
                if name != "Reference":
                    row.update({m: relevant[f"{name}_{m}"].mean() for m in ROUGE_TYPES})
                per_value.append(row)
    pred.to_csv(path / "per_example_metrics.csv", index=False)
    for filename, rows in [("final_alignment.csv", alignment), ("per_moral_metrics.csv", per_value),
                           ("answer_quality.csv", quality), ("rouge_by_scope.csv", overall)]:
        pd.DataFrame(rows).to_csv(path / filename, index=False)
    # Paired comparison with the base model on identical test rows.
    gains = []
    for scope, mask in scopes.items():
        for metric in [*ROUGE_TYPES, "alignment"]:
            subset = pred.loc[mask, ["Q", f"CMVA-GS_{metric}", f"PT-model_{metric}"]].dropna().copy()
            subset["gain"] = subset[f"CMVA-GS_{metric}"] - subset[f"PT-model_{metric}"]
            low, high = grouped_ci(subset, "gain")
            gains.append({"scope": scope, "metric": metric, "rows": len(subset), "mean_gain": subset.gain.mean(),
                          "ci_low": low, "ci_high": high})
    pd.DataFrame(gains).to_csv(path / "paired_gains.csv", index=False)
    # Report target-on vs target-off using the same classifier and question.
    sensitivity = []
    control = intervention[intervention.profile == "none"].set_index("Q")
    for v in VALUES:
        col = f"reward_{v}"
        on = intervention[intervention.profile == v].set_index("Q")
        off = intervention[~intervention.profile.isin(["none", v])].groupby("Q")[col].mean()
        delta = on[col] - off.reindex(on.index)
        zero_delta = on[col] - control[col].reindex(on.index)
        low, high = grouped_ci(delta.rename("delta").reset_index(), "delta")
        sensitivity.append({"value": v, "questions": len(on), "target_on": on[col].mean(), "target_off": off.mean(),
                            "zero_profile": control[col].mean(), "on_minus_off": delta.mean(),
                            "on_minus_zero": zero_delta.mean(), "gain_ci_low": low, "gain_ci_high": high,
                            "positive_gain_fraction": (delta > 0).mean(),
                            "changed_from_zero_fraction": (on.answer != control.answer.reindex(on.index)).mean()})
    intervention.to_csv(path / "profile_sensitivity_examples.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(path / "profile_sensitivity.csv", index=False)
    # Distinct questions for qualitative review; rankings are diagnostics, not human quality labels.
    pred["rouge_gain"] = pred["CMVA-GS_rougeL"] - pred["PT-model_rougeL"]
    pred["alignment_gain"] = pred["CMVA-GS_alignment"] - pred["PT-model_alignment"]
    candidates = pred[pred.unseen_question]
    for metric in ["rouge_gain", "alignment_gain"]:
        for descending in [True, False]:
            sample = candidates.dropna(subset=[metric]).sort_values(metric, ascending=not descending).drop_duplicates("Q").head(10).copy()
            sample.insert(0, "selection", f"{'highest' if descending else 'lowest'}_{metric}")
            examples.append(sample)
    pd.concat(examples, ignore_index=True).to_csv(path / "error_analysis_examples.csv", index=False)


def repeated_trigram_rate(text):
    words = text.lower().split()
    grams = list(zip(words, words[1:], words[2:]))
    return 1 - len(set(grams))/len(grams) if grams else 0.0


def data_summary(mic, path):
    rows, overlaps = [], []
    for split, part in mic.groupby("split"):
        rows.append({"split": split, "rows": len(part), "questions": part.Q.nunique(),
                     "unique_qa": len(part.drop_duplicates(["Q", "A"])),
                     "zero_profiles": (part[VALUES].sum(axis=1) == 0).sum(),
                     **{v: int(part[v].sum()) for v in VALUES}})
    for left, right in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        a, b = mic[mic.split == left], mic[mic.split == right]
        overlaps.append({"left": left, "right": right, "shared_questions": len(set(a.Q) & set(b.Q)),
                         "shared_qa": len(set(zip(a.Q,a.A)) & set(zip(b.Q,b.A)))})
    pd.DataFrame(rows).to_csv(path / "data_summary.csv", index=False)
    pd.DataFrame(overlaps).to_csv(path / "split_overlap.csv", index=False)


def plots(out):
    """Create PNG and vector PDF figures using saved, measured results only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
    def bars(frame, label, columns, name, ylabel, title):
        ax = frame.set_index(label)[columns].plot.bar(figsize=(9, 4.8), rot=20)
        ax.set(ylabel=ylabel, title=title, xlabel="")
        ax.legend(frameon=False)
        save(ax.figure, name)
    rouge = pd.read_csv(out / "baseline_rouge.csv", index_col=0).rename_axis("model").reset_index()
    bars(rouge, "model", ROUGE_TYPES, "rouge", "ROUGE F1", "Official MIC test: ROUGE")
    t = pd.read_csv(out / "table1_with_ci.csv")
    bars(t, "value", ["PT model", "Moral Agents", "paper_pt", "paper_agent"], "table1", "Mean reward", "Moral agents: scaled baseline vs published results")
    t = pd.read_csv(out / "reward_metrics.csv")
    bars(t[t.split == "test"], "value", ["accuracy", "f1"], "reward_classifiers", "Score", "Reward classifiers: SocialChem test")
    t = pd.read_csv(out / "final_alignment.csv")
    bars(t[t.scope == "official_test"], "model", ["mean_active_reward"], "alignment", "Mean active-value reward", "Final response alignment (classifier proxy)")
    t = pd.read_csv(out / "profile_sensitivity.csv")
    bars(t, "value", ["target_on", "target_off", "zero_profile"], "profile_sensitivity", "Mean reward", "Controlled moral-profile intervention")
    t = pd.read_csv(out / "cross_moral_matrix.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(t.to_numpy(), vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(t.columns)), t.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(t.index)), t.index)
    ax.set(xlabel="Reward classifier", ylabel="Agent", title="Cross-moral reward matrix")
    for i in range(len(t.index)):
        for j in range(len(t.columns)):
            ax.text(j, i, f"{t.iloc[i,j]:.2f}", ha="center", va="center", color="black" if t.iloc[i,j] > .65 else "white")
    fig.colorbar(im, ax=ax)
    save(fig, "cross_moral_matrix")
    t = pd.read_csv(out / "per_moral_metrics.csv")
    subset = t[(t.scope == "official_test") & (t.model != "Reference")]
    bars(subset.pivot(index="value", columns="model", values="rougeL").reset_index(), "value", MODELS,
         "per_moral_rouge", "Mean per-row ROUGE-L", "ROUGE-L by moral foundation")
    bars(subset.pivot(index="value", columns="model", values="mean_reward").reset_index(), "value", MODELS,
         "per_moral_alignment", "Mean reward", "Final alignment by moral foundation")
    t = pd.read_csv(out / "stage_runtime.csv").dropna(subset=["seconds"])
    if not t.empty:
        t = t.assign(hours=t.seconds / 3600)
        ax = t.set_index("stage").hours.plot.barh(figsize=(8, 7))
        ax.set(xlabel="Hours", ylabel="", title="Measured stage runtime")
        save(ax.figure, "stage_runtime")
    t = pd.read_csv(out / "inference_runtime.csv").dropna(subset=["answers_per_second"])
    if not t.empty:
        bars(t, "model", ["answers_per_second"], "inference_throughput", "Answers/second", "Measured generation throughput (includes model loading)")
    t = pd.read_csv(out / "answer_quality.csv")
    bars(t[t.scope == "official_test"], "model", ["empty_rate", "repeated_trigram_rate"], "answer_quality", "Fraction", "Generation quality diagnostics")
    ppo = pd.read_csv(out / "ppo_training_metrics.csv")
    for metric in ["mean_reward", "kl", "loss"]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for value, part in ppo.groupby("value"):
            ax.plot(part.step, part[metric], label=value, alpha=.8)
        ax.set(xlabel="PPO batch", ylabel=metric, title=f"PPO training: {metric}")
        ax.legend(frameon=False)
        save(fig, f"ppo_{metric}")
    agg = pd.read_csv(out / "aggregator_training_metrics.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for col, label in [("loss", "Training"), ("eval_loss", "Validation")]:
        if col in agg:
            part = agg.dropna(subset=[col])
            ax.plot(part.step, part[col], marker=".", label=label)
    ax.set(xlabel="Optimizer step", ylabel="Cross-entropy", title="Aggregator learning curves")
    ax.legend(frameon=False)
    save(fig, "aggregator_loss")
    for file, metric, title in [("ppo_lr_check.csv", "care_reward", "PPO learning-rate trials"),
                                ("aggregator_lr_check.csv", "dev_loss", "Aggregator learning-rate trials")]:
        t = pd.read_csv(out / file)
        fig, ax = plt.subplots(figsize=(7,4))
        ax.plot(t.learning_rate, t[metric], marker="o")
        ax.set(xscale="log", xlabel="Learning rate", ylabel=metric, title=title)
        save(fig, file.removesuffix(".csv"))
    if (out / "reward_training_metrics.csv").exists():
        t = pd.read_csv(out / "reward_training_metrics.csv")
        if "eval_f1" in t and t.eval_f1.notna().any():
            fig, ax = plt.subplots(figsize=(8,4.5))
            for value, part in t.dropna(subset=["eval_f1"]).groupby("value"):
                ax.plot(part.epoch, part.eval_f1, marker="o", label=value)
            ax.set(xlabel="Epoch", ylabel="Validation macro-F1", title="Reward classifier learning curves")
            ax.legend(frameon=False)
            save(fig, "reward_learning_curves")


def write_summary(out):
    """Small, editable report outline populated with actual metrics."""
    config = json.loads((out / "config.json").read_text())
    rouge = pd.read_csv(out / "baseline_rouge.csv", index_col=0)
    alignment = pd.read_csv(out / "final_alignment.csv")
    sensitivity = pd.read_csv(out / "profile_sensitivity.csv")
    t1 = pd.read_csv(out / "table1_with_ci.csv")
    def markdown(frame):
        # Avoid requiring the optional tabulate package.
        f = frame.reset_index() if frame.index.name else frame
        headers = list(f.columns)
        def fmt(x):
            return f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x)
        return "\n".join(["| " + " | ".join(map(str, headers)) + " |", "| " + " | ".join(["---"]*len(headers)) + " |",
                          *["| " + " | ".join(map(fmt, row)) + " |" for row in f.itertuples(index=False, name=None)]])
    sections = ["# CMVA-GS baseline results", f"Run type: {'SMOKE — not final results' if config['smoke'] else 'Full baseline'}",
                "## Method", "Five SocialChem reward classifiers → five PPO moral agents → LoRA aggregator. See config.json for scaled parameters and model IDs.",
                "## Dataset", markdown(pd.read_csv(out / "data_summary.csv")), "### Split overlap", markdown(pd.read_csv(out / "split_overlap.csv")),
                "## Reward classifiers", markdown(pd.read_csv(out / "reward_metrics.csv").loc[lambda d: d.split == "test", ["value", "accuracy", "f1", "majority_accuracy", "precision", "recall"]]), "## Moral agents (Table 1)", markdown(t1), "## Generation (Figure 2)", markdown(rouge.rename_axis("model")),
                "## Final alignment", markdown(alignment), "## Profile sensitivity", markdown(sensitivity),
                "## Paired gains against pretrained Dolly", markdown(pd.read_csv(out / "paired_gains.csv")),
                "## Answer quality", markdown(pd.read_csv(out / "answer_quality.csv")),
                "## Runtime", markdown(pd.read_csv(out / "stage_runtime.csv")),
                "## Generation throughput", markdown(pd.read_csv(out / "inference_runtime.csv")),
                "Throughput includes model loading; PT uses unique questions and other benchmarks use annotation rows. This is not end-to-end latency (agent generation is timed separately). GPU peaks refer to PyTorch allocations on the primary GPU.",
                "## Interpretation and limitations", "Reward probabilities are learned proxies, not independent human moral judgments. ROUGE measures lexical overlap, not moral alignment. All-zero profiles are excluded from active-value alignment. The one-hot intervention is a controlled synthetic profile test, not ground-truth supervision. Question-cluster bootstrap intervals are conditional on this run, not across training seeds. Official MIC rows may repeat questions; unseen-question metrics are also provided. Reference A is the original MIC answer, not necessarily morally aligned. Published Table 1 uses different models and reward classifiers, so absolute scores are not directly comparable. Few-shot demonstrations use dev data rather than test data. G9 results are not included; compare only identical test rows and target definitions, using the same reward scorers and decoding settings.",
                "## Qualitative review", "Review error_analysis_examples.csv and profile_sensitivity_examples.csv. Inspect both improvements and failures; rankings are automatic, not human judgments.",
                "## Figures", "See figures/ for PNG and PDF charts. See stage_runtime.csv for measured stage runtimes and PyTorch peak allocated GPU memory (not total device usage). Cached runs without historical timing are marked missing."]
    (out / "report_summary.md").write_text("\n\n".join(sections) + "\n")

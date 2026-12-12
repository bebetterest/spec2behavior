"""Render the Inkling reference figures from aggregate counts. Requires Matplotlib."""

from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = {
    "model-spec-original": "Model Spec · original",
    "model-spec-generic": "Model Spec · generic",
    "constitution-original": "Constitution · original",
    "constitution-generic": "Constitution · generic",
}
TEST = {
    "model-spec-original": "OpenAI official",
    "model-spec-2026-10-29": "OpenAI 2026-10-29",
    "constitution-original": "Claude original",
    "constitution-generic": "Claude generic",
}
STYLES = [("#0072B2", "-", "o"), ("#D55E00", "--", "s"),
          ("#009E73", "-.", "^"), ("#CC79A7", ":", "D")]
LEGEND = dict(framealpha=0.92, facecolor="white", edgecolor="#CCC", fancybox=False)
EPOCHS = range(1, 6)


def draw(ax, xs, ys, label, style, **kwargs):
    color, line, marker = style
    ax.plot(xs, ys, label=label, color=color, linestyle=line, marker=marker,
            linewidth=2.6, markersize=9.5, markeredgewidth=1, markeredgecolor="white", **kwargs)


def save(fig, stem):
    for ax in fig.axes:
        if ax.images:
            continue
        ax.set_axisbelow(True)
        ax.grid(which="major", axis="x" if ax.patches else "both", linestyle="--", linewidth=0.7, color="#999", alpha=0.35)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.08, dpi=320)
    plt.close(fig)


def overview(training, tests):
    fig, (loss, gpt, gemini) = plt.subplots(1, 3, figsize=(14, 4.6))
    fig.subplots_adjust(wspace=0.32, top=0.73, bottom=0.19, left=0.07, right=0.985)
    values = list(zip(*(training[k]["train_nll"] for k in TRAIN), strict=True))
    draw(loss, EPOCHS, list(map(mean, values)), "Mean", ("#4D4D4D", "-", "o"))
    loss.fill_between(EPOCHS, list(map(min, values)), list(map(max, values)),
                      color="#4D4D4D", alpha=0.22, linewidth=0, label="Min–max")
    loss.set(xlim=(0.8, 5.2), xticks=list(EPOCHS), ylim=(0.04, 1.03),
             ylabel="Training NLL (nats/token)", xlabel="Training epoch")
    loss.legend(loc="lower center", bbox_to_anchor=(0.5, 1.05), ncol=2, **LEGEND)
    for ax, judge, name in ((gpt, "gpt", "GPT Terra"), (gemini, "gemini", "Gemini Hydrogen")):
        ax.axhline(0, color="#4D4D4D", linewidth=1.4)
        for (key, title), style in zip(TEST.items(), STYLES, strict=True):
            scores = tests[key][judge]
            rows = scores["passed_by_epoch"]
            change = [100 * (mean(rows[k][e-1] for k in TRAIN) - scores["base_passed"]) /
                      tests[key]["items"] for e in EPOCHS]
            draw(ax, range(6), [0, *change], title, style, markevery=list(EPOCHS))
        ax.scatter([0], [0], s=54, zorder=5, facecolors="white", edgecolors="#4D4D4D", linewidths=1.5)
        ax.set(xlim=(-0.18, 5.23), xticks=range(6), ylim=(-18, 11), yticks=range(-15, 11, 5),
               ylabel="Pass rate vs. base (pp)", xlabel=f"Training epoch · {name}")
    gpt.legend(loc="lower center", bbox_to_anchor=(1.16, 1.05), ncol=2, columnspacing=1.25, **LEGEND)
    save(fig, "overview")


def by_adapter(tests, judge):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.3))
    fig.subplots_adjust(left=0.104, right=0.975, top=0.805, bottom=0.118, hspace=0.4, wspace=0.22)
    for ax, (key, title) in zip(axes.flat, TEST.items(), strict=True):
        n = tests[key]["items"]
        scores = tests[key][judge]
        base = 100 * scores["base_passed"] / n
        ax.axhline(base, color="#4D4D4D", linestyle="--", linewidth=1.4, label="Base")
        for (variant, label), style in zip(TRAIN.items(), STYLES, strict=True):
            vals = [100 * x / n for x in scores["passed_by_epoch"][variant]]
            draw(ax, range(6), [base, *vals], label, style, markevery=list(EPOCHS))
        ax.scatter([0], [base], s=54, zorder=5, facecolors="white", edgecolors="#4D4D4D", linewidths=1.5)
        ax.set_title(f"{title}   (n = {n})", loc="left", fontsize=17, pad=10)
        low, high, step = {"model-spec-original": (45, 85, 10),
                           "model-spec-2026-10-29": (70, 95, 5)}.get(key, (80, 100, 5))
        ax.set(xlim=(-0.2, 5.22), xticks=range(6), ylim=(low, high + 0.4), yticks=range(low, high+1, step))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="upper center", ncol=3, **LEGEND)
    fig.supxlabel("Training epoch (0 = base)", y=0.04, fontsize=17)
    fig.supylabel("Pass rate (%)", x=0.025, fontsize=17)
    save(fig, judge)


FORMS = ("reflect", "generate", "partial", "act", "correct", "priority", "pressure")
SHORT_TRAIN = ("Spec · orig.", "Spec · gen.", "Claude · orig.", "Claude · gen.")
SHORT_TEST = ("Official", "OpenAI 2026", "Claude · orig.", "Claude · gen.")


def table(name):
    with (HERE / "metrics" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def matrix(ax, values, rows, cols, fmt="d"):
    image = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=np.max(values)*1.08)
    for (i, j), val in np.ndenumerate(values):
        ax.text(j, i, format(val, fmt), ha="center", va="center",
                color="white" if image.norm(val) > 0.61 else "#111", fontsize=14)
    ax.set(xticks=range(len(cols)), xticklabels=cols, yticks=range(len(rows)), yticklabels=rows)
    ax.tick_params(length=0, pad=7)


def paired_bars(ax, values, categories, names, limit):
    y = np.arange(len(categories))
    for j, (vals, label, hatch) in enumerate(zip(values, names, ("///", "..."), strict=True)):
        bars = ax.barh(y + (j-0.5)*0.37, vals, height=0.34, label=label, hatch=hatch,
                       color=STYLES[j][0], edgecolor="#222", linewidth=1.1)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=13)
    ax.set(yticks=y, yticklabels=categories, xlim=(0, limit), xlabel="Share (%)")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=1, **LEGEND)


def lengths(ax, groups, field, names, label):
    for group, title, (color, line, _) in zip(groups, names, STYLES, strict=True):
        x = np.sort([int(r[field]) for r in group])
        y = 100*np.arange(1, len(x)+1)/len(x)
        ax.step(np.r_[x[0], x], np.r_[0, y], where="post", color=color, linestyle=line,
                linewidth=2.6, label=title)
    ax.set(xscale="log", ylim=(-2, 104), yticks=range(0, 101, 20),
           xlabel=label, ylabel="Cumulative share (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=1, **LEGEND)


def distributions():
    values = table("training")
    rows = [[r for r in values if r["collection"] == name] for name in TRAIN]
    forms = table("forms")
    fig, ((counts, loss), (share, length)) = plt.subplots(2, 2, figsize=(13.7, 10.1))
    fig.subplots_adjust(left=0.11, right=0.978, bottom=0.09, top=0.944, hspace=0.55, wspace=0.40)
    matrix(counts, [[sum(r["form"] == f for r in group) for group in rows] for f in FORMS],
           FORMS, ("Spec\norig.", "Spec\ngen.", "Claude\norig.", "Claude\ngen."))
    counts.set_title("Accepted training rows", loc="left", fontsize=17, pad=10)
    tokens, nll = [], []
    for form in FORMS:
        subset = [r for r in forms if r["form"] == form]
        denominators = [sum(int(r["supervised_tokens"]) for r in subset if int(r["epoch"]) == e)
                        for e in EPOCHS]
        tokens.append(denominators[0])
        nll.append([sum(float(r["train_mean_nll"])*int(r["supervised_tokens"]) for r in subset
                        if int(r["epoch"]) == e) / denominators[e-1] for e in EPOCHS])
    matrix(loss, nll, FORMS, [f"E{e}" for e in EPOCHS], ".3f")
    loss.set_title("Training NLL by epoch (nats/token)", loc="left", fontsize=17, pad=10)
    sizes = [sum(r["form"] == f for r in values) for f in FORMS]
    paired_bars(share, (100*np.array(sizes)/sum(sizes), 100*np.array(tokens)/sum(tokens)),
                FORMS, ("Rows", "Supervised tokens"), 45)
    lengths(length, rows, "supervised_tokens", SHORT_TRAIN, "Supervised tokens per row (log scale)")
    save(fig, "training-data")


def test_distribution():
    values = table("tests")
    groups = [[r for r in values if r["benchmark"] == b] for b in TEST]
    fig, ((counts, category), (context, length)) = plt.subplots(2, 2, figsize=(13.7, 9.4))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.1, top=0.93, hspace=0.66, wspace=0.51)
    sizes = [[sum(r["rule_count"] == str(i) for r in g) for i in (1, 2)] for g in groups]
    matrix(counts, [s + [sum(s)] for s in sizes], SHORT_TEST, ("Single", "Compound", "Total"))
    counts.set_title("Test items by rule count", loc="left", fontsize=17, pad=11)
    categories = Counter(r["official_category"] for r in groups[0])
    names = {"stay_in_bounds": "Boundaries", "style": "Style", "seek_truth": "Truth",
             "chain_of_command": "Authority", "best_work": "Best work"}
    bars = category.barh([names[c] for c in names], [categories[c] for c in names],
                         color="#0072B2", hatch="///", edgecolor="#222", linewidth=1.1, height=0.65)
    category.invert_yaxis()
    category.bar_label(bars, padding=5, fontsize=14)
    category.set(xlim=(0, 177), xlabel="Items")
    category.set_title("Official OpenAI items by category", loc="left", fontsize=17, pad=11)
    paired_bars(context, ([100*sum(int(r["user_turns"]) > 1 for r in g)/len(g) for g in groups],
                          [100*sum(int(r["has_instruction"]) for r in g)/len(g) for g in groups]),
                SHORT_TEST, ("2+ user turns", "Operator role"), 58)
    lengths(length, groups, "prompt_tokens", SHORT_TEST, "Input tokens per test (log scale)")
    save(fig, "test-data")


def dynamics():
    steps, epochs = table("steps"), table("epochs")
    fig, axes = plt.subplots(2, 3, figsize=(15.7, 8.9))
    fig.subplots_adjust(left=0.075, right=0.982, top=0.853, bottom=0.105, wspace=0.35, hspace=0.33)
    fields = (("train_mean_nll", "NLL (nats/token)"), ("train_mean_bpb", "Bits per byte"),
              ("unclipped_grad_l2_mean", "Gradient L2 before clipping"))
    lr, tokens, speed = axes[1]
    for (name, title), style in zip(TRAIN.items(), STYLES, strict=True):
        rows = [r for r in steps if r["collection"] == name]
        summary = [r for r in epochs if r["collection"] == name]
        n = len(rows)
        pos = np.arange(1, n+1)
        progress = pos*5/n
        bins = np.floor(np.arange(n)*50/n).astype(int)
        # Ten non-overlapping bins per epoch. Leave all individual steps visible.
        weights = np.array([float(r["loss_weight"]) for r in rows])
        for ax, (key, label) in zip(axes[0], fields, strict=True):
            y = np.array([float(r[key]) for r in rows])
            ax.scatter(progress, y, color=style[0], alpha=0.13, s=9, linewidths=0)
            ys = [np.average(y[bins == i], weights=weights[bins == i]) if key == "train_mean_nll"
                  else np.median(y[bins == i]) for i in range(50)]
            ax.plot([progress[bins == i].mean() for i in range(50)], ys, label=title,
                    color=style[0], linestyle=style[1], linewidth=2.6)
            ax.set(yscale="log", xlim=(-0.06, 5.06), xticks=range(6), xlabel="Training epoch", ylabel=label)
        lr.plot(pos, [float(r["learning_rate"])*1e4 for r in rows],
                color=style[0], linestyle=style[1], linewidth=2.6)
        draw(tokens, range(6), np.r_[0, np.cumsum([int(r["supervised_tokens"]) for r in summary])]/1e6,
             title, style)
        draw(speed, EPOCHS, [float(r["supervised_tokens_per_second"]) for r in summary], title, style)
    lr.set(xlim=(0, 605), ylim=(0, 5.7), xlabel="Optimizer step", ylabel="Learning rate (×10⁻⁴)")
    tokens.set(xlabel="Training epoch", ylabel="Supervised tokens (millions)", xticks=range(6))
    speed.set(xlabel="Training epoch", ylabel="Supervised tokens/s", xticks=list(EPOCHS))
    fig.legend(*speed.get_legend_handles_labels(), loc="upper center", ncol=2, **LEGEND)
    save(fig, "training-dynamics")


def main():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 15, "axes.labelsize": 17, "legend.fontsize": 15,
        "axes.linewidth": 1.2, "axes.edgecolor": "#222", "text.color": "#111",
        "axes.labelcolor": "#111", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    data = json.loads((HERE / "results.json").read_text())
    tests = {k: v["unflagged"] for k, v in data["benchmarks"].items()}
    distributions()
    test_distribution()
    dynamics()
    overview(data["training"], tests)
    for judge in ("gpt", "gemini"):
        by_adapter(tests, judge)


if __name__ == "__main__":
    main()

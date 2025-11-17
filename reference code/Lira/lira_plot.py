import argparse
import os
import scipy.stats
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve
import functools
import matplotlib

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

DATASETS = {
    "celeba-xlarge": "CelebA_XLarge",
    "fitz": "Fitz_ROI",
    "chexpert": "Chexpert",
}


def args_parser():
    parser = argparse.ArgumentParser(
        description="Plot ROC curve for LiRA on Fitzpatrick dataset"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="fitz",
        choices=["fitz", "celeba-xlarge", "chexpert"],
        help="Dataset to use",
    )
    parser.add_argument(
        "--num_shadow", type=int, default=16, help="The number of shadow models"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="lora",
        help="Training method (dp or baseline)",
    )
    parser.add_argument("--noise_multiplier", type=float, default=0.2)

    args = parser.parse_args()

    args.lira_path = f"./lira_{args.dataset}_{args.method}"
    if args.method == "dp":
        args.lira_path = args.lira_path + f"_nm{args.noise_multiplier}"
    return args


def sweep(score, x):
    """
    Compute a ROC curve and then return the FPR, TPR, AUC, and ACC.
    """
    fpr, tpr, _ = roc_curve(x, -score)
    acc = np.max(1 - (fpr + (1 - tpr)) / 2)
    return fpr, tpr, auc(fpr, tpr), acc


def generate_ours_online(
    train_keep,
    train_scores,
    test_scores,
    test_keep,
    in_size=100000,
    out_size=100000,
    fix_variance=False,
):
    dat_in = []
    dat_out = []
    for i in range(train_scores.shape[1]):
        dat_in.append(train_scores[:, i, :][train_keep[:, i] == 1])
        dat_out.append(train_scores[:, i, :][train_keep[:, i] == 0])

    in_size = min(min(map(len, dat_in)), in_size)
    out_size = min(min(map(len, dat_out)), out_size)

    dat_in = np.array([x[:in_size] for x in dat_in])
    dat_out = np.array([x[:out_size] for x in dat_out])
    mean_in = np.mean(dat_in, 1)
    mean_out = np.mean(dat_out, 1)

    if fix_variance:
        std_in = np.std(dat_in)
        std_out = np.std(dat_in)
    else:
        std_in = np.std(dat_in, 1)
        std_out = np.std(dat_out, 1)

    prediction = []
    answers = []

    for ans, sc in zip(test_keep, test_scores):
        pr_in = -scipy.stats.norm.logpdf(sc, mean_in, std_in + 1e-30)
        pr_out = -scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)
        score = pr_in - pr_out
        prediction.extend(score.mean(1))
        answers.extend(ans)

    return prediction, answers


def generate_ours_offline(
    train_keep,
    train_scores,
    test_scores,
    test_keep,
    in_size=100000,
    out_size=100000,
    fix_variance=False,
):
    dat_in = []
    dat_out = []

    for i in range(train_scores.shape[1]):
        dat_in.append(train_scores[:, i, :][train_keep[:, i] == 1])
        dat_out.append(train_scores[:, i, :][train_keep[:, i] == 0])

    out_size = min(min(map(len, dat_out)), out_size)
    dat_out = np.array([x[:out_size] for x in dat_out])
    mean_out = np.median(dat_out, 1)

    if fix_variance:
        std_out = np.std(dat_out)
    else:
        std_out = np.std(dat_out, 1)

    prediction = []
    answers = []
    for ans, sc in zip(test_keep, test_scores):
        score = scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)
        score = score.reshape(score.shape[0], -1)
        prediction.extend(score.mean(1))
        answers.extend(ans)
    return prediction, answers


def generate_global(train_keep, train_scores, test_scores, test_keep):
    prediction = []
    answers = []
    for ans, sc in zip(test_keep, test_scores):
        prediction.extend(-sc.mean(1))
        answers.extend(ans)
    return prediction, answers


def plot_ROC_curve(canaries_mask, keep, scores, fun, args):
    plt.figure(figsize=(4, 3))

    # Store results for saving
    results = []

    # Online method
    auc_online, acc_online, tpr_online = do_plot_all(
        functools.partial(generate_ours_online, fix_variance=False),
        keep[:, canaries_mask],
        scores[:, canaries_mask],
        "LiRA (online)\n",
    )
    results.append(
        {
            "method": "LiRA (online)",
            "auc": auc_online,
            "accuracy": acc_online,
            "tpr@1%fpr": tpr_online,
        }
    )

    # Global threshold method
    auc_global, acc_global, tpr_global = do_plot_all(
        generate_global,
        keep[:, canaries_mask],
        scores[:, canaries_mask],
        "Global threshold\n",
    )
    results.append(
        {
            "method": "Global threshold",
            "auc": auc_global,
            "accuracy": acc_global,
            "tpr@1%fpr": tpr_global,
        }
    )

    plt.semilogx()
    plt.semilogy()
    plt.xlim(1e-4, 1)
    plt.ylim(1e-4, 1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.plot([0, 1], [0, 1], ls="--", color="gray")
    plt.subplots_adjust(bottom=0.18, left=0.18, top=0.96, right=0.96)
    plt.legend(fontsize=8)

    # Generate filename with epsilon and key metrics
    filename = (
        f"fprtpr_{args.method}_{args.method}_auc{auc_online:.3f}_tpr{tpr_online:.3f}"
    )
    plt.savefig(os.path.join(args.lira_path, f"{filename}.png"))
    plt.savefig(os.path.join(args.lira_path, f"{filename}.pdf"))  # Save as PDF too
    plt.show()

    # Save results to a text file
    results_file = os.path.join(args.lira_path, f"results_{args.method}.txt")
    with open(results_file, "w") as f:
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Method: {args.method}\n")
        f.write(f"Noise Multiplier: {args.noise_multiplier}\n")
        f.write(f"Number of Shadow Models: {args.num_shadow}\n\n")
        for res in results:
            f.write(f"{res['method']}:\n")
            f.write(f"  AUC: {res['auc']:.4f}\n")
            f.write(f"  Accuracy: {res['accuracy']:.4f}\n")
            f.write(f"  TPR@1%FPR: {res['tpr@1%fpr']:.4f}\n\n")


def do_plot_all(fn, keep, scores, legend=""):
    all_predictions = []
    all_answers = []

    for i in range(0, len(keep)):
        mask = np.zeros(len(keep), dtype=bool)
        mask[i : i + 1] = True
        prediction, answers = fn(keep[~mask], scores[~mask], scores[mask], keep[mask])
        all_predictions.extend(prediction)
        all_answers.extend(answers)

    fpr, tpr, auc_score, acc = sweep(
        np.array(all_predictions), np.array(all_answers, dtype=bool)
    )
    low = tpr[np.where(fpr < 0.01)[0][-1]] if np.any(fpr < 0.01) else 0  # TPR@1%FPR
    print(
        f"Attack {legend}   AUC {auc_score:.4f}, Accuracy {acc:.4f}, TPR@1%FPR {low:.4f}"
    )

    metric_text = f"auc={auc_score:.3f}, tpr@1%={low:.3f}"
    plt.plot(fpr, tpr, label=legend + metric_text)

    return auc_score, acc, low


if __name__ == "__main__":
    args = args_parser()

    # Load scores and indices
    score_path = os.path.join(args.lira_path, "scores")
    scores, indices = [], []
    for idx in range(args.num_shadow):
        scores.append(np.load(os.path.join(score_path, f"score_{idx}.npy")))
        indices.append(
            np.load(os.path.join(args.lira_path, f"indices/indice_{idx}.npy"))
        )
    scores = np.array(scores)  # Shape: (num_shadow, num_samples, num_augmentations=2)

    # Build keep matrix
    num_samples = scores.shape[1]
    keep = []
    for i in range(scores.shape[0]):
        mask = np.zeros(num_samples)
        mask[indices[i]] = 1
        keep.append(mask)
    keep = np.array(keep)  # Shape: (num_shadow, num_samples)

    # Define canaries mask
    canary_indices = np.load(os.path.join(args.lira_path, "canary_indices.npy"))
    canaries_mask = np.zeros(num_samples, dtype=bool)
    canaries_mask[canary_indices] = True

    print(
        f"Scores shape: {scores.shape}, Canaries mask shape: {canaries_mask.shape}, Keep shape: {keep.shape}"
    )

    # Plot ROC curve and save results
    plot_ROC_curve(canaries_mask, keep, scores, do_plot_all, args)

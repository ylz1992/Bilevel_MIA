# mia_eval.py

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm


class Attacker(nn.Module):
    """
    Simple 1D MLP attacker: input is a scalar score (e.g., loss or s(x,y)),
    output is p(member).
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x


def train_attacker(attacker, train_loader, test_loader, device, epochs=20):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(attacker.parameters(), lr=1e-3)

    best_acc, best_auc, best_tpr_1_fpr = 0.0, 0.0, 0.0

    for epoch in range(epochs):
        attacker.train()
        running_loss = 0.0
        with tqdm(train_loader, desc=f"Attacker Epoch {epoch+1}/{epochs}", leave=False) as pbar:
            for feats, labels in pbar:
                feats = feats.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = attacker(feats)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                pbar.set_postfix({"loss": running_loss / len(train_loader)})

        # eval
        attacker.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for feats, labels in test_loader:
                feats = feats.to(device)
                labels = labels.to(device)
                probs = attacker(feats)
                all_probs.append(probs.cpu())
                all_labels.append(labels.cpu())

        all_probs = torch.cat(all_probs).numpy().ravel()
        all_labels = torch.cat(all_labels).numpy().ravel()

        if all_labels.min() == all_labels.max():
            # degenerate case
            continue

        auc = roc_auc_score(all_labels, all_probs)
        fpr, tpr, _ = roc_curve(all_labels, all_probs)
        # TPR at FPR >= 0.01 (1%)
        if (fpr >= 0.01).any():
            tpr_1 = tpr[(fpr >= 0.01).argmax()]
        else:
            tpr_1 = 0.0

        acc = ((all_probs > 0.5).astype(float) == all_labels).mean()

        if auc > best_auc:
            best_auc = auc
            best_tpr_1_fpr = tpr_1
            best_acc = acc

    return best_acc, best_auc, best_tpr_1_fpr


def compute_mia_metrics(
    m0,
    m1,
    x_member_uint8,
    y_member,
    x_nonmember_uint8,
    y_nonmember,
    device,
    batch_size,
    eval_transform,
    use_relative_score=True,
):
    """
    Compute loss-based MIA metrics:
      - build a 1D feature per sample (loss or ell1 - ell0),
      - train small attacker,
      - return (acc, auc, TPR@1%FPR).
    """

    m0.eval()
    m1.eval()

    # Collect scores
    member_scores = []
    nonmember_scores = []

    member_loader = DataLoader(
        TensorDataset(x_member_uint8, y_member), batch_size=batch_size, shuffle=False
    )
    nonmember_loader = DataLoader(
        TensorDataset(x_nonmember_uint8, y_nonmember),
        batch_size=batch_size,
        shuffle=False,
    )

    with torch.no_grad():
        for x, y in member_loader:
            x = x.to(device).float() / 255.0
            x = eval_transform(x)
            y = y.to(device).long()

            logits0 = m0(x)
            ell0 = nn.functional.cross_entropy(logits0, y, reduction="none")

            if use_relative_score:
                logits1 = m1(x)
                ell1 = nn.functional.cross_entropy(logits1, y, reduction="none")
                s = ell1 - ell0
            else:
                s = ell0

            member_scores.append(s.cpu())

        for x, y in nonmember_loader:
            x = x.to(device).float() / 255.0
            x = eval_transform(x)
            y = y.to(device).long()

            logits0 = m0(x)
            ell0 = nn.functional.cross_entropy(logits0, y, reduction="none")

            if use_relative_score:
                logits1 = m1(x)
                ell1 = nn.functional.cross_entropy(logits1, y, reduction="none")
                s = ell1 - ell0
            else:
                s = ell0

            nonmember_scores.append(s.cpu())

    member_scores = torch.cat(member_scores)
    nonmember_scores = torch.cat(nonmember_scores)

    # Build attacker dataset: feature = score, label = 1 (member) / 0 (non-member)
    feats = torch.cat(
        [member_scores.unsqueeze(1), nonmember_scores.unsqueeze(1)], dim=0
    )
    labels = torch.cat(
        [
            torch.ones(len(member_scores), 1),
            torch.zeros(len(nonmember_scores), 1),
        ],
        dim=0,
    )

    # Simple random split
    N = feats.size(0)
    idx = torch.randperm(N)
    split = int(0.8 * N)
    train_idx, test_idx = idx[:split], idx[split:]

    train_feats, test_feats = feats[train_idx], feats[test_idx]
    train_labels, test_labels = labels[train_idx], labels[test_idx]

    train_loader = DataLoader(
        TensorDataset(train_feats, train_labels), batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(test_feats, test_labels), batch_size=batch_size, shuffle=False
    )

    attacker = Attacker().to(device)
    acc, auc, tpr_1 = train_attacker(attacker, train_loader, test_loader, device)

    return acc, auc, tpr_1
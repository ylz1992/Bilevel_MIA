
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms, models

from bilevel_penalty import BilevelPenalty
from MIA_eval import compute_mia_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Hyperparameters ----------------
LR_U = 0.1
LR_V = 1e-4
N_EPOCHS = 100
N_ITER = 3
BATCH_SIZE = 128

RHO_0 = 1e-3
LAMB_0 = 1e-2
EPS_0 = 1e-2
NU_0 = 1e-4

C_RHO = 1.1
C_LAMB = 0.9
C_EPS = 0.9

# ---- NEW data split sizes (CIFAR-10) ----  # <<< CHANGED
N_TOTAL_TRAIN = 50000
N_TOTAL_TEST = 10000

N_REF   = 10000   # for m1
N_MAIN  = 40000   # remaining pool for membership splits

N_TR_M  = 10000   # train members for m0 / attacker train
N_TR_NM = 10000   # train non-members for upper level / attacker train
N_TE_M  = 10000   # test members for attacker
N_TE_NM = 10000   # test non-members for attacker

N_CLASSES = 10
NOISE_RATIO = 0.1

PRETRAIN_M1_EPOCHS = 20
PRETRAIN_M0_EPOCHS = 10

print(f"Running on device: {DEVICE}")
print(
    f"Data split (train 50k): {N_REF}(ref) + {N_MAIN}(main = tr_m/tr_nm/te_m/te_nm), "
    f"test set: {N_TOTAL_TEST} images"
)

# ---------------- CIFAR-10 data ----------------
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.0), ratio=(0.75, 1.33)),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

# eval / test: just normalize after scaling to [0,1]
eval_transform = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)

print("Loading CIFAR-10 ...")
full_train_dataset = datasets.CIFAR10(root="./data", train=True, download=True)
test_dataset       = datasets.CIFAR10(root="./data", train=False, download=True)

train_images = torch.tensor(full_train_dataset.data).permute(0, 3, 1, 2)
train_labels = torch.tensor(full_train_dataset.targets)
test_images  = torch.tensor(test_dataset.data).permute(0, 3, 1, 2)
test_labels  = torch.tensor(test_dataset.targets)

# ----------- NEW: random split of 50k train -----------  # <<< CHANGED

# 1) 10k ref + 40k main
perm_train = torch.randperm(N_TOTAL_TRAIN)
ref_idx    = perm_train[:N_REF]
main_idx   = perm_train[N_REF:]

x_ref = train_images[ref_idx]
y_ref = train_labels[ref_idx]

x_main = train_images[main_idx]
y_main = train_labels[main_idx]

# 2) split 40k main -> 10k tr_m, 10k tr_nm, 10k te_m, 10k te_nm
perm_main = torch.randperm(N_MAIN)
tr_m_idx  = perm_main[:N_TR_M]
tr_nm_idx = perm_main[N_TR_M:N_TR_M + N_TR_NM]
te_m_idx  = perm_main[N_TR_M + N_TR_NM:N_TR_M + N_TR_NM + N_TE_M]
te_nm_idx = perm_main[N_TR_M + N_TR_NM + N_TE_M:]

x_tr_m,  y_tr_m  = x_main[tr_m_idx],  y_main[tr_m_idx]     # train members
x_tr_nm, y_tr_nm = x_main[tr_nm_idx], y_main[tr_nm_idx]     # train non-members
x_te_m,  y_te_m  = x_main[te_m_idx],  y_main[te_m_idx]      # attacker test members
x_te_nm, y_te_nm = x_main[te_nm_idx], y_main[te_nm_idx]     # attacker test non-members

print(f"Reference images for m1: {len(x_ref)}")
print(f"Train members (tr_m) for m0: {len(x_tr_m)}")
print(f"Train non-members (tr_nm) for upper level/MIA: {len(x_tr_nm)}")
print(f"MIA test members (te_m): {len(x_te_m)}, test non-members (te_nm): {len(x_te_nm)}")

# ----------- Inject label noise into tr_m for m0 -----------  # <<< CHANGED

y_tr_m_noisy = y_tr_m.clone()
n_noisy = int(N_TR_M * NOISE_RATIO)
noisy_indices = torch.randperm(N_TR_M)[:n_noisy]
noisy_mask = torch.zeros(N_TR_M, dtype=torch.bool)
noisy_mask[noisy_indices] = True

for i in noisy_indices:
    true_label = y_tr_m_noisy[i]
    new_label = torch.randint(0, N_CLASSES, (1,))
    while new_label == true_label:
        new_label = torch.randint(0, N_CLASSES, (1,))
    y_tr_m_noisy[i] = new_label

print(f"Injected noise into {noisy_mask.sum().item()} labels in tr_m")

# -------------- DataLoaders --------------

ref_loader = DataLoader(TensorDataset(x_ref, y_ref), batch_size=BATCH_SIZE, shuffle=True)

# "val_loader" here = MIA member test split (10k te_m) just for a secondary metric
val_loader = DataLoader(                                      
    TensorDataset(x_te_m, y_te_m),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

full_test_loader = DataLoader(                                
    TensorDataset(test_images, test_labels),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# For logging clean training accuracy (on clean tr_m only)
clean_train_loader = DataLoader(                              # <<< CHANGED
    TensorDataset(x_tr_m[~noisy_mask], y_tr_m[~noisy_mask]),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# ---------------- Helper: evaluation ----------------

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE).float() / 255.0
            x = eval_transform(x)
            y = y.to(DEVICE).long()
            out = model(x)
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def simple_train_loop(model, loader, epochs=100):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=LR_V)
    for epoch in range(epochs):
        for x, y in loader:
            x = x.to(DEVICE).float() / 255.0
            x = eval_transform(x)
            y = y.to(DEVICE).long()

            optimizer.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 20 == 0 or epoch == epochs - 1:
            acc = evaluate(model, loader)
            print(f"  Pretrain epoch {epoch+1}/{epochs}, loss={loss.item():.4f}, train acc={acc:.2f}%")


# ---------------- Models m0, m1 ----------------

m0 = models.resnet18(num_classes=N_CLASSES).to(DEVICE)
m1 = models.resnet18(num_classes=N_CLASSES).to(DEVICE)

# Pretrain m1 on reference set
print("=== Pretraining m1 on reference set ===")
simple_train_loop(m1, ref_loader, epochs=PRETRAIN_M1_EPOCHS)
m1.eval()
for p in m1.parameters():
    p.requires_grad = False

m1_ref_acc = evaluate(m1, ref_loader)
m1_test_acc = evaluate(m1, full_test_loader)
print(f"m1 ref acc (on 10k ref): {m1_ref_acc:.2f}%")
print(f"m1 test acc (on 10k CIFAR test): {m1_test_acc:.2f}%")

# ---------- select 5k clean data from tr_m for warm start ----------  # <<< CHANGED
clean_indices = torch.where(~noisy_mask)[0]
n_warm = min(5000, clean_indices.numel())
perm_clean = torch.randperm(clean_indices.numel())
warm_indices = clean_indices[perm_clean[:n_warm]]

x_warm = x_tr_m[warm_indices]
y_warm = y_tr_m[warm_indices]

warm_loader = DataLoader(
    TensorDataset(x_warm, y_warm),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

print("=== Pretraining m0 on 5k clean tr_m subset ===")
simple_train_loop(m0, warm_loader, epochs=PRETRAIN_M0_EPOCHS)
pre_test_acc = evaluate(m0, full_test_loader)
print(f"m0 pretrain test acc (10k CIFAR test): {pre_test_acc:.2f}%")


# ---------------- Initialize importance_atanh on tr_m ----------------  # <<< CHANGED

importance_atanh = torch.zeros(N_TR_M, device=DEVICE, requires_grad=True)

m0.eval()
with torch.no_grad():
    y_tr_m_preds = []
    tr_m_eval_loader = DataLoader(
        TensorDataset(x_tr_m, y_tr_m_noisy),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    for x_batch, _ in tr_m_eval_loader:
        x_batch = x_batch.to(DEVICE).float() / 255.0
        x_batch = eval_transform(x_batch)
        preds = m0(x_batch).argmax(1)
        y_tr_m_preds.append(preds.cpu())
    y_tr_m_preds = torch.cat(y_tr_m_preds)

    ind_correct = (y_tr_m_preds == y_tr_m_noisy)
    ind_incorrect = ~ind_correct

    val_correct = torch.atanh(torch.tensor(2.0 * 0.8 - 1.0))
    val_incorrect = torch.atanh(torch.tensor(2.0 * 0.2 - 1.0))

    importance_atanh.data[ind_correct] = val_correct
    importance_atanh.data[ind_incorrect] = val_incorrect

imp_init = 0.5 * (torch.tanh(importance_atanh) + 1.0)
print(f"Initial importance (clean): {imp_init[~noisy_mask].mean():.4f}")
print(f"Initial importance (noisy): {imp_init[noisy_mask].mean():.4f}")


# ---------------- Instantiate BilevelPenalty ----------------

trainer = BilevelPenalty(
    m0=m0,
    m1=m1,
    importance_atanh_list=[importance_atanh],
    lr_u=LR_U,
    lr_v=LR_V,
    rho_0=RHO_0,
    lamb_0=LAMB_0,
    eps_0=EPS_0,
    nu_0=NU_0,
    c_rho=C_RHO,
    c_lamb=C_LAMB,
    c_eps=C_EPS,
    device=DEVICE,
)

indices_train      = np.arange(N_TR_M)    # indices into tr_m   # <<< CHANGED
indices_nonmember_tr = np.arange(N_TR_NM) # into tr_nm          # <<< CHANGED

print("=== Starting bilevel training ===")
for epoch in range(N_EPOCHS):
    m0.train()
    np.random.shuffle(indices_train)
    nb_batches = int(np.ceil(N_TR_M / BATCH_SIZE))

    for b in range(nb_batches):
        start, end = b * BATCH_SIZE, min((b + 1) * BATCH_SIZE, N_TR_M)
        ind_tr = indices_train[start:end]

        # sample non-member indices from tr_nm
        ind_nm = np.random.choice(indices_nonmember_tr, size=len(ind_tr), replace=True)

        # raw uint8 tensors
        x_ll_uint8 = x_tr_m[ind_tr]
        y_ll = y_tr_m_noisy[ind_tr]
        x_j_uint8 = x_tr_nm[ind_nm]
        y_j = y_tr_nm[ind_nm]

        # lower-level train batch (augmented, normalized)
        x_ll_aug = torch.stack([train_transform(img) for img in x_ll_uint8]).to(DEVICE)
        y_ll = y_ll.to(DEVICE).long()

        # eval-style member batch for f_mia (no aug, normalized)
        x_i_eval = x_ll_uint8.to(DEVICE).float() / 255.0
        x_i_eval = eval_transform(x_i_eval)
        y_i_eval = y_ll  # same labels

        # eval-style non-member batch
        x_j_eval = x_j_uint8.to(DEVICE).float() / 255.0
        x_j_eval = eval_transform(x_j_eval)
        y_j_eval = y_j.to(DEVICE).long()

        # bilevel update
        f_mia_val, gvnorm, gv_nu, lamb_g = trainer.update(
            x_ll_train=x_ll_aug,
            y_ll_train=y_ll,
            idx_ll=ind_tr,
            x_i_eval=x_i_eval,
            y_i_eval=y_i_eval,
            x_j_eval=x_j_eval,
            y_j_eval=y_j_eval,
            niter=N_ITER,
        )

    # renormalize importance_atanh (same as TF code)
    with torch.no_grad():
        importance = 0.5 * (torch.tanh(importance_atanh.data) + 1.0)
        importance_norm = 0.5 * importance / torch.mean(importance)
        importance_clip = torch.clamp(importance_norm, min=1e-5, max=1.0 - 1e-5)
        importance_atanh.data = torch.atanh(2.0 * importance_clip - 1.0)

    trainer.update_params()

    # logging
    rho_t, lamb_t = trainer.rho_t.item(), trainer.lamb_t.item()
    print(
        f"Epoch {epoch+1}/{N_EPOCHS} "
        f"(rho={rho_t:.2e}, lamb={lamb_t:.2e}): "
        f"f_mia={f_mia_val:.4f}, gvnorm={gvnorm:.4f}, gv_nu={gv_nu:.4f}, lamb_g={lamb_g:.4f}"
    )

    test_acc = evaluate(m0, full_test_loader)   # 10k CIFAR test
    val_acc  = evaluate(m0, val_loader)         # 10k te_m (MIA member-test split)
    clean_train_acc = evaluate(m0, clean_train_loader)
    print(f"  Test acc (10k test): {test_acc:.2f}%, "
          f"Val acc (te_m): {val_acc:.2f}%, "
          f"clean acc (tr_m clean): {clean_train_acc:.2f}%")

    imp_final = 0.5 * (torch.tanh(importance_atanh) + 1.0)
    imp_clean = imp_final[~noisy_mask].mean().item()
    imp_noisy = imp_final[noisy_mask].mean().item()
    print(f"  Importance (clean): {imp_clean:.4f}, (noisy): {imp_noisy:.4f}")

    # Optional: ASR evaluation every few epochs
    if (epoch + 1) % 10 == 0:
        print("  [MIA eval] Computing attacker metrics...")
        acc_mia, auc_mia, tpr1 = compute_mia_metrics(
            m0=m0,
            m1=m1,
            x_member_uint8=x_tr_m,      # train members only      # <<< CHANGED
            y_member=y_tr_m,
            x_nonmember_uint8=x_tr_nm,  # train non-members only  # <<< CHANGED
            y_nonmember=y_tr_nm,
            device=DEVICE,
            batch_size=BATCH_SIZE,
            eval_transform=eval_transform,
            use_relative_score=True,
        )
        print(
            f"  [MIA] attacker acc={acc_mia:.3f}, auc={auc_mia:.3f}, TPR@1%FPR={tpr1:.3f}"
        )

print("=== Bilevel training finished ===")
final_test_acc = evaluate(m0, full_test_loader)
print(f"Final test accuracy (10k CIFAR test): {final_test_acc:.2f}%")
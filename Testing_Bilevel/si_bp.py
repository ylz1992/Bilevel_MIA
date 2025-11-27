# Yilun denoising test_modified the upper level
# Penalty method
# Warm Start
## h_lower = f + (0.5 * rho * ||∇v g||^2) + (lambda * g) + (∇v g^T * nu)
## h_upper = h_upper = f + (0.5 * rho * ||∇v g||^2) + (∇v g^T * nu)

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
import numpy as np
import sys
import random

# --------------------------------------------------
# 1. Hyperparameters (from the TF script)
# --------------------------------------------------
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

USE_WARM_START = False

LR_U = 1.0          # lr_u = 3
LR_V = 1e-4         # lr_v = 1E-4
N_EPOCHS = 30      # nepochs = 200
N_ITER = 30         # niter = 20 (T in paper)
BATCH_SIZE = 500    # batch_size = 200

RHO_0 = 1e-2        # rho_0 = 1E-2
LAMB_0 = 1e-2       # lamb_0 = 1E-2
EPS_0 = 1e-2        # eps_0 = 1E-2
NU_0 = 1e-4         # nu_0 = 1E-4

C_RHO = 1.1         # c_rho = 1.1
C_LAMB = 0.9        # c_lamb = 0.9
C_EPS = 0.9         # c_eps = 0.9

N_TRAIN = 40000     # points = 40000
N_VAL = 10000       # val_points = 10000
N_CLASSES = 2
NOISE_RATIO = 0.25  # corrupt = int(0.25 * ...)

print(f"Running on device: {DEVICE}")

# --------------------------------------------------
# 2. Model Definition (Matches Keras Code)
# [cite: 902-905]
# --------------------------------------------------
class Cifar10Model(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # Keras: Conv2D(48, (3, 3), padding='same') -> padding=1
        # Keras: Conv2D(48, (3, 3)) -> padding=0
        
        # Input: (B, 3, 32, 32)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1),   nn.ReLU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=0),  nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        ) # Out: (B, 48, 15, 15)
        
        self.block2 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, padding=1),  nn.ReLU(),
            nn.Conv2d(96, 96, kernel_size=3, padding=0),  nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        ) # Out: (B, 96, 6, 6)
        
        self.block3 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(192, 192, kernel_size=3, padding=0), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        ) # Out: (B, 192, 2, 2)
        
        self.flatten = nn.Flatten()
        
        # Keras Flatten() -> 192 * 2 * 2 = 768
        self.classifier = nn.Sequential(
            nn.Linear(192 * 2 * 2, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256),        nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x

# --------------------------------------------------
# 3. Data Loading and Preparation
# --------------------------------------------------

# Transforms from TF 'ImageDataGenerator'
# This transform takes a single uint8 tensor (as passed in the loop)
train_transform = transforms.Compose([
    transforms.ToPILImage(), # From tensor to PIL for transforms
    transforms.RandomRotation(15), 
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.0), ratio=(0.75, 1.33)),
    transforms.ToTensor(), # Back to float32 tensor [0,1]
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)) # CIFAR-10 stats
])

# We will manually scale the tensor to [0,1] before normalization
test_transform = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))


# Load full training set (50k)
full_train_dataset = datasets.CIFAR10(root='./data', train=True, download=True)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True)

# Load all data into memory as uint8 tensors
train_images = torch.tensor(full_train_dataset.data).permute(0, 3, 1, 2) # (50k, 3, 32, 32)
train_labels = torch.tensor(full_train_dataset.targets)
test_images = torch.tensor(test_dataset.data).permute(0, 3, 1, 2)
test_labels = torch.tensor(test_dataset.targets)


#------------class control-------

# Choose two classes, e.g., cat (3) vs dog (5)
CLASS_A = 3
CLASS_B = 5

# Filter train
mask_train = (train_labels == CLASS_A) | (train_labels == CLASS_B)
train_images = train_images[mask_train]
train_labels = train_labels[mask_train]

# Filter test
mask_test = (test_labels == CLASS_A) | (test_labels == CLASS_B)
test_images = test_images[mask_test]
test_labels = test_labels[mask_test]

# Remap labels: CLASS_A -> 0, CLASS_B -> 1
train_labels = (train_labels == CLASS_B).long()
test_labels  = (test_labels == CLASS_B).long()

N_TOTAL = train_images.size(0)
N_TRAIN = int(0.8 * N_TOTAL)
N_VAL   = N_TOTAL - N_TRAIN


#------------------------------



# Split into 40k train, 10k val
x_train = train_images[:N_TRAIN]
y_train_true = train_labels[:N_TRAIN]
x_val = train_images[N_TRAIN:]
y_val = train_labels[N_TRAIN:]

# Inject 25% label noise
y_train_noisy = y_train_true.clone()
n_noisy = int(N_TRAIN * NOISE_RATIO)
noisy_indices = torch.randperm(N_TRAIN)[:n_noisy]

# Create a boolean mask for noisy samples
noisy_mask = torch.zeros(N_TRAIN, dtype=torch.bool)
noisy_mask[noisy_indices] = True

for i in noisy_indices:
    true_label = y_train_noisy[i]
    new_label = torch.randint(0, N_CLASSES, (1,))
    while new_label == true_label:
        new_label = torch.randint(0, N_CLASSES, (1,))
    y_train_noisy[i] = new_label

print(f"Loaded {len(x_train)} training images, {len(x_val)} validation images.")
print(f"Injected noise into {noisy_mask.sum().item()} training labels.")

# Dataloader for simple evaluation/pre-training
val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=BATCH_SIZE, shuffle=False)

# ==== NEW: define reference/target index split (20k/20k out of 40k) ====
ref_indices = np.arange(0, N_TRAIN // 2)          # 0..19999 for m1 (reference)
target_indices = np.arange(N_TRAIN // 2, N_TRAIN) # 20000..39999 for bilevel on m0

ref_loader = DataLoader(
    TensorDataset(x_train[ref_indices], y_train_true[ref_indices]),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

# --------------------------------------------------
# 4. BilevelPenalty Class (with nu term AND new upper level)
# --------------------------------------------------

def l2norm_sq(xs):
    return sum(torch.sum(t ** 2) for t in xs)

# ==== MODIFIED: Replaced old BilevelPenalty with new version using m0/m1 and f_mia = s_i.mean() ====
class BilevelPenalty:
    """
    Bilevel optimizer with:
      - lower level g(u, v): weighted training CE (same as before)
      - upper level f_mia(u, v) = mean s_i, where
        s_i = CE(m1(x_i), y_i) - CE(m0(x_i), y_i).
      m1 is frozen, m0 is trainable.
    """

    def __init__(
        self,
        m0,
        m1,
        importance_atanh_list,
        lr_u,
        lr_v,
        rho_0,
        lamb_0,
        eps_0,
        nu_0,
        c_rho,
        c_lamb,
        c_eps,
        device,
    ):
        self.m0 = m0  # target model (trainable)
        self.m1 = m1  # reference model (frozen)
        self.u = list(importance_atanh_list)  # list of tensors (atanh-space)
        self.v = list(m0.parameters())
        self.device = device

        # Penalty parameters
        self.rho_t = torch.tensor(rho_0, device=device)
        self.lamb_t = torch.tensor(lamb_0, device=device)
        self.eps_t = torch.tensor(eps_0, device=device)
        self.c_rho = c_rho
        self.c_lamb = c_lamb
        self.c_eps = c_eps

        # Lagrange multipliers ν (one tensor per v-parameter)
        self.nu = [torch.full_like(p, nu_0, device=device) for p in self.v]

        # Optimizers for u and v
        self.optim_u = optim.Adam(self.u, lr=lr_u)
        self.optim_v = optim.Adam(self.v, lr=lr_v)

    # ---------- Lower-level objective g(u, v) (unchanged idea) ----------

    def g(self, x_train_batch, y_train_batch, idx_batch):
        """
        Weighted training loss:
          g(u, v) = sum_i w_i * CE(m0(x_i), y_i) / sum_i w_i
        with w_i = 0.5 * (tanh(importance_atanh_i) + 1) in [0, 1].
        """
        out = self.m0(x_train_batch)  # logits
        loss_vec = F.cross_entropy(out, y_train_batch, reduction="none")

        # importance weights in [0,1]
        w = 0.5 * (torch.tanh(self.u[0][idx_batch]) + 1.0)

        return torch.sum(w * loss_vec) / (torch.sum(w) + 1e-6)

    def compute_g_terms(self, x_ll, y_ll, idx_ll):
        g_val = self.g(x_ll, y_ll, idx_ll)
        dgdv = torch.autograd.grad(g_val, self.v, create_graph=True)
        return g_val, dgdv

    # ---------- Upper-level objective f_mia(u, v) ----------

    def f_mia(self, x_i_eval, y_i_eval, x_j_eval, y_j_eval):
        """
        Membership inference surrogate (here just s_i.mean()):
          s_i = CE(m1(x_i), y_i) - CE(m0(x_i), y_i),
          f_mia = mean_i s_i.
        Only x_i_eval / y_i_eval are used; x_j_eval / y_j_eval are ignored for now.
        Inputs x_* should already be preprocessed (float in [0,1], normalized).
        """
        # m0 forward (with grad)
        logits0_i = self.m0(x_i_eval)

        # m1 forward (no grad)
        with torch.no_grad():
            logits1_i = self.m1(x_i_eval)

        # per-sample CE losses
        ell_tar_i = F.cross_entropy(logits0_i, y_i_eval, reduction="none")
        ell_ref_i = F.cross_entropy(logits1_i, y_i_eval, reduction="none")

        # scores: higher = more member-like (here: how much better m0 vs m1)
        # s_i = ell0_i - ell1_i
        s_i = ell_ref_i - ell_tar_i
        
        # s_i is negative for member

        # Return mean score as upper-level objective
        # add validation loss add to the max loss, 
        return s_i.max()

    # ---------- One bilevel update ----------

    def update(
        self,
        x_ll_train,
        y_ll_train,
        idx_ll,
        x_i_eval,
        y_i_eval,
        x_j_eval,
        y_j_eval,
        niter,
    ):
        """
        One bilevel step:
          - v-update: T steps minimizing h_lower = f_mia + penalty(g, ∇g)
          - u-update: 1 step minimizing h_upper = f_mia + penalty(g, ∇g)
        """
        # ----- v-update loop (inner level) -----
        self.m0.train()
        for _ in range(niter):
            g_val, dgdv = self.compute_g_terms(x_ll_train, y_ll_train, idx_ll)
            f_val = self.f_mia(x_i_eval, y_i_eval, x_j_eval, y_j_eval)

            gvnorm = 0.5 * self.rho_t * l2norm_sq(dgdv)         # 0.5 * rho * ||∇v g||^2
            lamb_g = self.lamb_t * g_val                        # lambda * g
            gv_nu = sum(torch.sum(g * n) for g, n in zip(dgdv, self.nu))  # ∇v g^T nu

            h_lower = f_val + gvnorm + lamb_g + gv_nu

            self.optim_v.zero_grad()
            h_lower.backward()
            self.optim_v.step()

        # ----- u-update (outer level) -----
        # recompute g and ∇g with updated v
        g_val, dgdv = self.compute_g_terms(x_ll_train, y_ll_train, idx_ll)

        gvnorm = 0.5 * self.rho_t * l2norm_sq(dgdv)
        gv_nu = sum(torch.sum(g * n) for g, n in zip(dgdv, self.nu))

        f_val = self.f_mia(x_i_eval, y_i_eval, x_j_eval, y_j_eval)

        h_upper = f_val + gvnorm + gv_nu

        self.optim_u.zero_grad()
        h_upper.backward()
        self.optim_u.step()

        # ----- ν-update -----
        with torch.no_grad():
            for n, g in zip(self.nu, dgdv):
                n.add_(self.rho_t * g)

        # return pieces for logging
        return f_val.item(), gvnorm.item(), gv_nu.item(), (self.lamb_t * g_val).item()

    # ---------- penalty parameter update ----------

    def update_params(self):
        self.rho_t.mul_(self.c_rho)
        self.lamb_t.mul_(self.c_lamb)
        self.eps_t.mul_(self.c_eps)

# --------------------------------------------------
# 5. Helper Functions (Train/Eval)
# --------------------------------------------------

def evaluate(model, loader, transform):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            # Manually scale uint8 [0,255] to float32 [0,1]
            x = (x.float() / 255.0).to(DEVICE)
            y = y.long().to(DEVICE)
            
            # Apply test (non-aug) transform (which is just normalization)
            x = transform(x)
            out = model(x)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return 100 * correct / total

def simple_train(model, loader, transform, epochs=100):
    """For pre-training on some dataset (val set, ref set, etc.)."""
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=LR_V)
    for epoch in range(epochs):
        for x, y in loader:
            # Manually scale uint8 [0,255] to float32 [0,1]
            x = (x.float() / 255.0).to(DEVICE)
            y = y.long().to(DEVICE)
            
            # Apply test (non-aug) transform (which is just normalization)
            x = transform(x)
            
            optimizer.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()
        
        if (epoch + 1) % 50 == 0 or epoch == epochs - 1:
            acc = evaluate(model, loader, transform)
            print(f"  Pre-train Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Acc: {acc:.2f}%")

# define evaluate loss helper function
def evaluate_loss(model, loader, transform):
    model.eval()
    total_loss = 0.0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = (x.float() / 255.0).to(DEVICE)
            y = y.long().to(DEVICE)
            x = transform(x)
            out = model(x)
            # sum reduction so we can average later
            loss = F.cross_entropy(out, y, reduction="sum")
            total_loss += loss.item()
            total += y.size(0)
    return total_loss / total

# --------------------------------------------------
# 6. Main Training Script
# --------------------------------------------------

# ==== MODIFIED: create m0 (target) and m1 (reference) instead of single 'model' ====
m0 = Cifar10Model(num_classes=N_CLASSES).to(DEVICE)  # target model
m1 = Cifar10Model(num_classes=N_CLASSES).to(DEVICE)  # reference model

# --- Pre-train m0 with val data (Warm Start) ---
if USE_WARM_START:
    print("--- Starting Pre-training m0 on Validation Set ---")
    simple_train(m0, val_loader, test_transform, epochs=101) # Match TF: 101 epochs
    pre_test_acc = evaluate(m0, test_loader, test_transform)
    print(f"--- Pre-training m0 Done. Test Acc: {pre_test_acc:.2f}% ---")
else:
    print("--- Skipping model pretraining (no warm start) ---")

# ==== NEW: Train m1 on 20k reference subset and freeze it ====
print("--- Training reference model m1 on 20k reference subset ---")
simple_train(m1, ref_loader, test_transform, epochs=50)
ref_test_acc = evaluate(m1, test_loader, test_transform)
print(f"--- Reference model m1 training done. Test Acc: {ref_test_acc:.2f}% ---")

for p in m1.parameters():
    p.requires_grad_(False)

# --- Initialize importance_atanh based on pre-trained m0 (Warm Start) ---

importance_atanh = torch.zeros(N_TRAIN, device=DEVICE, requires_grad=True)  # ==== MOVED here so we can write .data easily
if USE_WARM_START:
    print("--- Initializing Importance Weights (Warm Start) ---")
    m0.eval()
    with torch.no_grad():
        y_train_preds = []
        # We use the raw uint8 tensors
        train_eval_loader = DataLoader(TensorDataset(x_train, y_train_noisy), batch_size=BATCH_SIZE, shuffle=False)
        for x_batch, _ in train_eval_loader:
            x_batch = x_batch.to(DEVICE)

            # Manually scale and apply test_transform
            x_batch_scaled = x_batch.float() / 255.0
            x_batch_norm = test_transform(x_batch_scaled)

            preds = m0(x_batch_norm).argmax(1)
            y_train_preds.append(preds.cpu())

        y_train_preds = torch.cat(y_train_preds)

        # We compare preds against the NOISY labels
        ind_correct = (y_train_preds == y_train_noisy)
        ind_incorrect = ~ind_correct

        val_correct = torch.atanh(torch.tensor(2. * 0.8 - 1.0))
        val_incorrect = torch.atanh(torch.tensor(2. * 0.2 - 1.0))

        importance_atanh.data[ind_correct] = val_correct
        importance_atanh.data[ind_incorrect] = val_incorrect

    imp_init = 0.5 * (torch.tanh(importance_atanh) + 1.0)

    print(f"Initial importance (clean): {imp_init[~noisy_mask].mean():.4f}")
    print(f"Initial importance (noisy): {imp_init[noisy_mask].mean():.4f}")
else:
    print("--- Skipping importance warm start (uniform 0.5 weights) ---")

# ==== MODIFIED: create trainer with m0, m1 and new BilevelPenalty ====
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

# --- Bilevel Training ---
print("--- Starting Bilevel Training ---")

# ==== MODIFIED: use only target_indices (20k) for bilevel training of m0 ====
indices_train = target_indices.copy()
indices_val = np.arange(N_VAL)

for epoch in range(N_EPOCHS):
    m0.train()
    np.random.shuffle(indices_train)
    
    nb_batches = int(np.ceil(len(indices_train) / BATCH_SIZE))
    
    for batch in range(nb_batches):
        # Get train batch indices (subset of target_indices)
        start, end = batch * BATCH_SIZE, min((batch + 1) * BATCH_SIZE, len(indices_train))
        ind_tr = indices_train[start:end]
        
        # Get val batch indices (random choice, like TF code)
        ind_val = np.random.choice(indices_val, size=(len(ind_tr)), replace=True)
        
        # Get data from memory (raw uint8 tensors)
        x_ll, y_ll = x_train[ind_tr], y_train_noisy[ind_tr]
        x_ul, y_ul = x_val[ind_val], y_val[ind_val]
        
        # Move labels to device
        y_ll = y_ll.long().to(DEVICE)
        y_ul = y_ul.long().to(DEVICE)
        
        # Apply augmentation (on CPU) and stack
        x_ll_aug = torch.stack([train_transform(img) for img in x_ll])
        x_ul_aug = torch.stack([train_transform(img) for img in x_ul])

        # Move augmented tensors to GPU
        x_ll_aug = x_ll_aug.to(DEVICE)
        x_ul_aug = x_ul_aug.to(DEVICE)
        
        # ==== MODIFIED: call trainer.update with extra eval arguments ====
        # Here we use the same batch x_ll_aug / y_ll as x_i_eval,
        # and x_ul_aug / y_ul as x_j_eval (currently unused in f_mia).
        f, gvnorm, gv_nu, lamb_g = trainer.update(
            x_ll_aug, y_ll, ind_tr,
            x_ll_aug, y_ll,   # x_i_eval, y_i_eval (member-like)
            x_ul_aug, y_ul,   # x_j_eval, y_j_eval (non-member or other eval set; unused now)
            N_ITER,
        )
        
    # --- Renormalize importance_atanh (from TF code) ---
    with torch.no_grad():
        importance = 0.5 * (torch.tanh(importance_atanh.data) + 1.0)
        importance_norm = 0.5 * importance / torch.mean(importance)
        importance_clip = torch.clamp(importance_norm, min=1e-5, max=1.0 - 1e-5)
        importance_atanh.data = torch.atanh(2. * importance_clip - 1.)
        
    # --- Log and Evaluate ---
    trainer.update_params() # Update rho, lamb, eps
    
    if (epoch + 1) % 1 == 0:
        rho_t, lamb_t = trainer.rho_t.item(), trainer.lamb_t.item()
        print(f"Epoch {epoch+1}/{N_EPOCHS} (rho={rho_t:.2e}, lamb={lamb_t:.2e}): "
              f"f={f:.4f}, gvnorm={gvnorm:.4f}, gv_nu={gv_nu:.4f}, lamb_g={lamb_g:.4f}")
        
        test_acc = evaluate(m0, test_loader, test_transform)
        val_acc = evaluate(m0, val_loader, test_transform)
        test_loss = evaluate_loss(m0, test_loader, test_transform) # test loss and val loss
        val_loss = evaluate_loss(m0, val_loader, test_transform)

        print(
            f"  Test Acc: {test_acc:.2f}%, Val Acc: {val_acc:.2f}% "
            f"(Test CE: {test_loss:.4f}, Val CE: {val_loss:.4f})"
        )
        
        imp_final = 0.5 * (torch.tanh(importance_atanh) + 1.0)
        
        imp_clean = imp_final[~noisy_mask].mean().item()
        imp_noisy = imp_final[noisy_mask].mean().item()
        
        print(f"  Importance (Clean): {imp_clean:.4f}, Importance (Noisy): {imp_noisy:.4f}")
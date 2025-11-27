# Yilun denoising test_ Modified the Upper level 
# ApproxGrad method
# Warm Start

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
# 1. Hyperparameters (matched to TF version)
# --------------------------------------------------
DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'

USE_WARM_START = True

LR_U = 1e-3        # lr_u = 1E0
LR_V = 1e-3     # lr_v = 1E-5
LR_P = 1e-3     # lr_p = 1E-4
SIG   = 1e-2    # sig  = 1E-3

N_EPOCHS = 100     # nepochs = 201
N_ITER   = 1      # niter1 = 1  (v steps per outer it)
BATCH_SIZE = 500   # batch_size = 200

N_TRAIN = 40000    # points = 40000
N_VAL   = 10000    # val_points = 10000
N_CLASSES = 2
NOISE_RATIO = 0.25 # corrupt = int(0.25 * len(X_train))

print(f"Running on device: {DEVICE}")

# --------------------------------------------------
# 2. Model Definition (Matches Keras Code)
# --------------------------------------------------
class Cifar10Model(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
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

train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(15), 
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.0), ratio=(0.75, 1.33)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

test_transform = transforms.Normalize(
    (0.4914, 0.4822, 0.4465),
    (0.2023, 0.1994, 0.2010)
)

full_train_dataset = datasets.CIFAR10(root='./data', train=True, download=True)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True)

train_images = torch.tensor(full_train_dataset.data).permute(0, 3, 1, 2) # (50k, 3, 32, 32)
train_labels = torch.tensor(full_train_dataset.targets)
test_images  = torch.tensor(test_dataset.data).permute(0, 3, 1, 2)
test_labels  = torch.tensor(test_dataset.targets)

# ----------choose classes----------------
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
#-----------------------------------------

# -------redefine the N_train and N_val---------
N_TOTAL = train_images.size(0)
N_TRAIN = int(0.8 * N_TOTAL)
N_VAL   = N_TOTAL - N_TRAIN
# -------------------------------------------

x_train = train_images[:N_TRAIN]
y_train_true = train_labels[:N_TRAIN]
x_val   = train_images[N_TRAIN:]
y_val   = train_labels[N_TRAIN:]

y_train_noisy = y_train_true.clone()
n_noisy = int(N_TRAIN * NOISE_RATIO)
noisy_indices = torch.randperm(N_TRAIN)[:n_noisy]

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

val_loader  = DataLoader(TensorDataset(x_val,   y_val),   batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=BATCH_SIZE, shuffle=False)

# --------------------------------------------------
# 4. ApproxGrad Bilevel Class
# --------------------------------------------------

def hessian_vector_product(ys, xs, vs):
    grad_ys = torch.autograd.grad(ys, xs, create_graph=True, retain_graph=True)
    grad_dot_v = 0.0
    for g, v in zip(grad_ys, vs):
        grad_dot_v = grad_dot_v + (g * v).sum()
    hvp = torch.autograd.grad(grad_dot_v, xs, create_graph=True, retain_graph=True)
    return hvp

class BilevelApproxGrad:
    """
    ApproxGrad bilevel optimizer for importance weights u (atanh-space)
    and model parameters v.

    Upper-level objective f is now the same form as Code2's f_mia:
      f(u, v) = mean_i [ CE(m1(x_i), y_i) - CE(m0(x_i), y_i) ],
    where:
      - m0 = current model (global `model`)
      - m1 = frozen reference model (global `model_ref`)
    """

    def __init__(self, u, v, lr_u, lr_v, device,
                 lr_p=LR_P, niter_p=1, sig=SIG):
        self.u = list(u)  # [importance_atanh]
        self.v = list(v)  # model parameters
        self.device = device
        self.sig = sig
        self.niter_p = niter_p

        self.p = [torch.zeros_like(v_i, requires_grad=True) for v_i in self.v]

        self.optim_u = optim.Adam(self.u, lr=lr_u)
        self.optim_v = optim.Adam(self.v, lr=lr_v)
        self.optim_p = optim.Adam(self.p, lr=lr_p)

    # ---------- UPPER-LEVEL OBJECTIVE (CHANGED) ----------
    def f(self, x, y):
        """
        f_mia(x, y) = mean_i [ CE(m1(x_i), y_i) - CE(m0(x_i), y_i) ]
        using global models: model (m0) and model_ref (m1).
        """
        # m0 forward (trainable)
        logits0 = model(x)

        # m1 forward (frozen reference, no grad)
        with torch.no_grad():
            logits1 = model_ref(x)

        ell0 = F.cross_entropy(logits0, y, reduction='none')
        ell1 = F.cross_entropy(logits1, y, reduction='none')
        s_i = ell0 - ell1  # same as in Code2: CE(m1) - CE(m0)

        return s_i.mean()
    # ------------------------------------------------------

    def g(self, x, y, idx):
        out = model(x)
        loss_vec = F.cross_entropy(out, y, reduction='none')
        w = 0.5 * (torch.tanh(self.u[0][idx]) + 1.0)
        return torch.sum(w * loss_vec) / (torch.sum(w) + 1e-6)

    def update(self, x_ll, y_ll, idx_ll, x_ul, y_ul, niter_v):
        # 1) v-steps on g (same as before)
        for _ in range(niter_v):
            self.optim_v.zero_grad()
            g_val = self.g(x_ll, y_ll, idx_ll)
            g_val.backward()
            self.optim_v.step()

        # 2) p-steps: approx solve (H_vv g) p ≈ ∇_v f
        h_residual = 0.0
        for _ in range(self.niter_p):
            self.optim_p.zero_grad()

            g_val_p = self.g(x_ll, y_ll, idx_ll)
            f_val_p = self.f(x_ul, y_ul)

            gvvp = hessian_vector_product(g_val_p, self.v, self.p)
            fv = torch.autograd.grad(f_val_p, self.v, retain_graph=True)

            h = 0.0
            for hvp_i, p_i, fv_i in zip(gvvp, self.p, fv):
                h = h + ((hvp_i + self.sig * p_i - fv_i) ** 2).sum()

            h.backward()
            self.optim_p.step()
            h_residual = h.detach().item()

        # 3) u-step (same ApproxGrad structure, but now f is f_mia)
        self.optim_u.zero_grad()

        g_val_u = self.g(x_ll, y_ll, idx_ll)
        gvs = torch.autograd.grad(g_val_u, self.v, create_graph=True)

        gvp = 0.0
        for gv_i, p_i in zip(gvs, self.p):
            gvp = gvp + (gv_i * p_i.detach()).sum()

        f_val_u = self.f(x_ul, y_ul)

        w_all = 0.5 * (torch.tanh(self.u[0]) + 1.0)
        reg_u = 0 * w_all.sum()  # keep as 0; structure unchanged

        f_modified = f_val_u - gvp + reg_u
        f_modified.backward()
        self.optim_u.step()

        return f_val_u.item(), g_val_u.item(), h_residual, 0.0

# --------------------------------------------------
# 5. Helper Functions (Train/Eval)
# --------------------------------------------------

def evaluate(model, loader, transform):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = (x.float() / 255.0).to(DEVICE)
            y = y.long().to(DEVICE)
            x = transform(x)
            out = model(x)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return 100 * correct / total

def simple_train(model, loader, transform, epochs=100):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=LR_V)
    for epoch in range(epochs):
        for x, y in loader:
            x = (x.float() / 255.0).to(DEVICE)
            y = y.long().to(DEVICE)
            x = transform(x)
            
            optimizer.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()
        
        if (epoch + 1) % 50 == 0 or epoch == epochs - 1:
            acc = evaluate(model, loader, transform)
            print(f"  Pre-train Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Val Acc: {acc:.2f}%")

# --------------------------------------------------
# 6. Main Training Script
# --------------------------------------------------

# Trainable target model m0
model = Cifar10Model(num_classes=N_CLASSES).to(DEVICE)

# --- Pre-train on Validation Set (Warm Start) ---
print("--- Starting Pre-training on Validation Set ---")
simple_train(model, val_loader, test_transform, epochs=101)
pre_test_acc = evaluate(model, test_loader, test_transform)
print(f"--- Pre-training Done. Test Acc: {pre_test_acc:.2f}% ---")

# ---------- NEW: reference model m1 = frozen copy of pre-trained model ----------
model_ref = Cifar10Model(num_classes=N_CLASSES).to(DEVICE)
model_ref.load_state_dict(model.state_dict())
for p in model_ref.parameters():
    p.requires_grad_(False)
# -------------------------------------------------------------------------------

# u parameters (importance weights)
importance_atanh = torch.zeros(N_TRAIN, device=DEVICE, requires_grad=True)

trainer = BilevelApproxGrad(
    u=[importance_atanh],
    v=list(model.parameters()),
    lr_u=LR_U,
    lr_v=LR_V,
    device=DEVICE,
    lr_p=LR_P,
    niter_p=1,   # niter2 = 1
    sig=SIG
)


if USE_WARM_START:
    print("--- Initializing Importance Weights (Warm Start) ---")
    model.eval()
    with torch.no_grad():
        y_train_preds = []
        train_eval_loader = DataLoader(
            TensorDataset(x_train, y_train_noisy),
            batch_size=BATCH_SIZE,
            shuffle=False
        )
        for x_batch, _ in train_eval_loader:
            x_batch = x_batch.to(DEVICE)
            x_batch_scaled = x_batch.float() / 255.0
            x_batch_norm = test_transform(x_batch_scaled)
            preds = model(x_batch_norm).argmax(1)
            y_train_preds.append(preds.cpu())

        y_train_preds = torch.cat(y_train_preds)

        ind_correct   = (y_train_preds == y_train_noisy)
        ind_incorrect = ~ind_correct

        val_correct   = torch.atanh(torch.tensor(2. * 0.8 - 1.0))
        val_incorrect = torch.atanh(torch.tensor(2. * 0.2 - 1.0))

        importance_atanh.data[ind_correct]   = val_correct
        importance_atanh.data[ind_incorrect] = val_incorrect

    imp_init = 0.5 * (torch.tanh(importance_atanh) + 1.0)
    print(f"Initial importance (clean): {imp_init[~noisy_mask].mean():.4f}")
    print(f"Initial importance (noisy): {imp_init[noisy_mask].mean():.4f}")
else:
    print("--- Skipping importance warm start (uniform 0.5 weights) ---")

print("--- Starting Bilevel Training ---")
indices_train = np.arange(N_TRAIN)
indices_val   = np.arange(N_VAL)

for epoch in range(N_EPOCHS):
    model.train()
    np.random.shuffle(indices_train)
    
    nb_batches = int(np.ceil(N_TRAIN / BATCH_SIZE))
    
    for batch in range(nb_batches):
        start, end = batch * BATCH_SIZE, min((batch + 1) * BATCH_SIZE, N_TRAIN)
        ind_tr  = indices_train[start:end]
        ind_val = np.random.choice(indices_val, size=(len(ind_tr)), replace=True)
        
        x_ll, y_ll = x_train[ind_tr], y_train_noisy[ind_tr]
        x_ul, y_ul = x_val[ind_val],   y_val[ind_val]
        
        y_ll = y_ll.long().to(DEVICE)
        y_ul = y_ul.long().to(DEVICE)
        
        x_ll_aug = torch.stack([train_transform(img) for img in x_ll])
        x_ul_aug = torch.stack([train_transform(img) for img in x_ul])

        x_ll_aug = x_ll_aug.to(DEVICE)
        x_ul_aug = x_ul_aug.to(DEVICE)
        
        f_val, g_val, h_residual, _ = trainer.update(
            x_ll_aug, y_ll, ind_tr, x_ul_aug, y_ul, N_ITER
        )
        
    # LR schedule: halve lr_u and lr_v every 20 epochs (like TF code)
    if (epoch + 1) % 20 == 0:
        for pg in trainer.optim_u.param_groups:
            pg['lr'] *= 0.5
        for pg in trainer.optim_v.param_groups:
            pg['lr'] *= 0.5
    
    # Renormalize importance_atanh (same as TF)
    with torch.no_grad():
        importance = 0.5 * (torch.tanh(importance_atanh.data) + 1.0)
        importance = 0.5 * importance / torch.mean(importance)
        importance = torch.clamp(importance, min=1e-5, max=1.0 - 1e-5)
        importance_atanh.data = torch.atanh(2. * importance - 1.)
    
    if epoch % 1 == 0:
        mean_imp = (0.5 * (torch.tanh(importance_atanh) + 1.0)).mean().item()
        print(f"Epoch {epoch}/{N_EPOCHS-1} noise={n_noisy} f={f_val:.4f} g={g_val:.4f} h={h_residual:.4f}")
        test_acc = evaluate(model, test_loader, test_transform)
        train_acc = evaluate(model, DataLoader(TensorDataset(x_train, y_train_true),
                                               batch_size=BATCH_SIZE, shuffle=False), test_transform)
        val_acc  = evaluate(model, val_loader, test_transform)
        print(f"  Test Acc:  {test_acc:.2f}%")
        print(f"  Train Acc: {train_acc:.2f}%")
        print(f"  Val Acc:   {val_acc:.2f}%")
        imp_final = 0.5 * (torch.tanh(importance_atanh) + 1.0)
        imp_clean = imp_final[~noisy_mask].mean().item()
        imp_noisy = imp_final[noisy_mask].mean().item()
        print(f"  mean importance={mean_imp:.4f}, "
              f"clean={imp_clean:.4f}, noisy={imp_noisy:.4f}")
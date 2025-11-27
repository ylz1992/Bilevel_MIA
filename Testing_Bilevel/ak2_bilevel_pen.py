# Akshy denoising test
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
DEVICE = 'cuda:1' if torch.cuda.is_available() else 'cpu'

USE_WARM_START = True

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

# --------------------------------------------------
# 4. BilevelPenalty Class (with nu term)
# --------------------------------------------------
def l2norm_sq(xs):
    return sum(torch.sum(t ** 2) for t in xs)

class BilevelPenalty:
    def __init__(self, u, v, lr_u, lr_v, rho_0, lamb_0, eps_0, nu_0, c_rho, c_lamb, c_eps, device):
        self.u = list(u) # Importance weights (atanh space)
        self.v = list(v) # Model parameters
        self.device = device
        
        # Hyperparameters
        self.rho_t = torch.tensor(rho_0, device=device)
        self.lamb_t = torch.tensor(lamb_0, device=device)
        self.eps_t = torch.tensor(eps_0, device=device)
        self.c_rho = c_rho
        self.c_lamb = c_lamb
        self.c_eps = c_eps
        
        # Lagrange multipliers (nu)
        self.nu = [torch.full_like(p, nu_0, device=device) for p in self.v]
        
        # Optimizers
        self.optim_u = optim.Adam(self.u, lr=lr_u)
        self.optim_v = optim.Adam(self.v, lr=lr_v)

    def f(self, x, y):
        # Upper-level loss (validation set)
        out = model(x)
        return F.cross_entropy(out, y) # Mean reduction
    
    def g(self, x, y, idx):
        # Lower-level loss (weighted training set)
        out = model(x)
        loss_vec = F.cross_entropy(out, y, reduction='none')
        
        # Match TF: 0.5*(tanh(importance_atanh) + 1.)
        w = 0.5 * (torch.tanh(self.u[0][idx]) + 1.0) 
        
        # Match TF: sum(w * loss) / sum(w)
        return torch.sum(w * loss_vec) / (torch.sum(w) + 1e-6)

    def compute_g_terms(self, x_ll, y_ll, idx_ll):
        # Helper to get g and its gradient w.r.t v
        g_val = self.g(x_ll, y_ll, idx_ll)
        dgdv = torch.autograd.grad(g_val, self.v, create_graph=True)
        return g_val, dgdv

    def update(self, x_ll, y_ll, idx_ll, x_ul, y_ul, niter):
        
        # --- v-update loop (T steps) ---
        for _ in range(niter):
            g_val, dgdv = self.compute_g_terms(x_ll, y_ll, idx_ll)
            
            f_val = self.f(x_ul, y_ul)
            
            # Penalty terms from Algorithm 2
            gvnorm = 0.5 * self.rho_t * l2norm_sq(dgdv)     # 0.5 * rho * ||∇v g||^2
            lamb_g = self.lamb_t * g_val                   # lambda * g
            gv_nu = sum(torch.sum(g * n) for g, n in zip(dgdv, self.nu)) # ∇v g^T * nu
            
            # Lower-level objective (f_tilde_2 in paper)
            h_lower = f_val + gvnorm + lamb_g + gv_nu
            
            self.optim_v.zero_grad()
            h_lower.backward() # Computes ∇v(h_lower)
            self.optim_v.step()

        # --- u-update step (1 step) ---
        # Re-compute terms with updated v
        g_val, dgdv = self.compute_g_terms(x_ll, y_ll, idx_ll)
        f_val = self.f(x_ul, y_ul)
        
        gvnorm = 0.5 * self.rho_t * l2norm_sq(dgdv)
        gv_nu = sum(torch.sum(g * n) for g, n in zip(dgdv, self.nu))
        
        # Upper-level objective (f_tilde_1 in paper)
        # Note: No lambda * g term here
        h_upper = f_val + gvnorm + gv_nu
        
        self.optim_u.zero_grad()
        h_upper.backward() # Computes ∇u(h_upper) via implicit differentiation
        self.optim_u.step()
        
        # --- nu-update step ---
        with torch.no_grad():
            for n, g in zip(self.nu, dgdv):
                n.add_(self.rho_t * g) # nu_k+1 = nu_k + rho * ∇v g
        
        return f_val.item(), gvnorm.item(), gv_nu.item(), lamb_g.item()

    def update_params(self):
        # Update penalty parameters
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
    """For pre-training on validation set."""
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
        
        if (epoch + 1) % 50 == 0:
            acc = evaluate(model, loader, transform)
            print(f"  Pre-train Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Val Acc: {acc:.2f}%")

# --------------------------------------------------
# 6. Main Training Script
# --------------------------------------------------

model = Cifar10Model(num_classes=N_CLASSES).to(DEVICE)

# u parameters (importance weights)
importance_atanh = torch.zeros(N_TRAIN, device=DEVICE, requires_grad=True)

trainer = BilevelPenalty(
    u=[importance_atanh], v=list(model.parameters()),
    lr_u=LR_U, lr_v=LR_V,
    rho_0=RHO_0, lamb_0=LAMB_0, eps_0=EPS_0, nu_0=NU_0,
    c_rho=C_RHO, c_lamb=C_LAMB, c_eps=C_EPS,
    device=DEVICE
)

# --- Pre-train with val data (Warm Start) ---
if USE_WARM_START:
    print("--- Starting Pre-training on Validation Set ---")
    simple_train(model, val_loader, test_transform, epochs=101) # Match TF: 101 epochs
    pre_test_acc = evaluate(model, test_loader, test_transform)
    print(f"--- Pre-training Done. Test Acc: {pre_test_acc:.2f}% ---")
else:
    print("--- Skipping model pretraining (no warm start) ---")

# --- Initialize importance_atanh based on pre-trained model ---
if USE_WARM_START:
    print("--- Initializing Importance Weights (Warm Start) ---")
    model.eval()
    with torch.no_grad():
        y_train_preds = []
        # We use the raw uint8 tensors
        train_eval_loader = DataLoader(TensorDataset(x_train, y_train_noisy), batch_size=BATCH_SIZE, shuffle=False)
        for x_batch, _ in train_eval_loader:
            x_batch = x_batch.to(DEVICE)

            # Manually scale and apply test_transform
            x_batch_scaled = x_batch.float() / 255.0
            x_batch_norm = test_transform(x_batch_scaled)

            preds = model(x_batch_norm).argmax(1)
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


# --- Bilevel Training ---
print("--- Starting Bilevel Training ---")
indices_train = np.arange(N_TRAIN)
indices_val = np.arange(N_VAL)

for epoch in range(N_EPOCHS):
    model.train()
    np.random.shuffle(indices_train)
    
    nb_batches = int(np.ceil(N_TRAIN / BATCH_SIZE))
    
    for batch in range(nb_batches):
        # Get train batch indices
        start, end = batch * BATCH_SIZE, min((batch + 1) * BATCH_SIZE, N_TRAIN)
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
        # This creates new CPU tensors x_ll_aug and x_ul_aug
        x_ll_aug = torch.stack([train_transform(img) for img in x_ll])
        x_ul_aug = torch.stack([train_transform(img) for img in x_ul])

        # --- FIX: Move the *final* augmented tensors to the GPU ---
        x_ll_aug = x_ll_aug.to(DEVICE)
        x_ul_aug = x_ul_aug.to(DEVICE)
        # --- END FIX ---
        
        # Run one bilevel update
        f, gvnorm, gv_nu, lamb_g = trainer.update(
            x_ll_aug, y_ll, ind_tr, x_ul_aug, y_ul, N_ITER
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
        
        test_acc = evaluate(model, test_loader, test_transform)
        val_acc = evaluate(model, val_loader, test_transform)
        print(f"  Test Acc: {test_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        imp_final = 0.5 * (torch.tanh(importance_atanh) + 1.0)
        
        imp_clean = imp_final[~noisy_mask].mean().item()
        imp_noisy = imp_final[noisy_mask].mean().item()
        
        print(f"  Importance (Clean): {imp_clean:.4f}, Importance (Noisy): {imp_noisy:.4f}")
# bilevel_penalty.py

import torch
import torch.nn.functional as F
import torch.optim as optim


def l2norm_sq(xs):
    return sum(torch.sum(t ** 2) for t in xs)


class BilevelPenalty:
    """
    Bilevel optimizer with:
      - lower level g(u, v): weighted training CE
      - upper level f(u, v) = f_mia(u, v): membership-inference surrogate
        based on score s(x, y) = ell1(x, y) - ell0(x, y),
        and margin = s_member - s_nonmember (want to minimize this).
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

    # ---------- Lower-level objective g(u, v) ----------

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
     # print w_i, might exploting and shrinking
    # ---------- Upper-level objective f_mia(u, v) ----------

    def f_mia(self, x_i_eval, y_i_eval, x_j_eval, y_j_eval):
        """
        Membership inference surrogate:
          s(x, y; v) = ell1(x, y) - ell0(x, y)
          margin = s_member - s_nonmember
          f_mia = max(margin)

        Inputs x_* should already be preprocessed (float in [0,1], normalized).
        """
        # m0 forward (with grad)
        logits0_i = self.m0(x_i_eval)
        logits0_j = self.m0(x_j_eval)

        # m1 forward (no grad)
        with torch.no_grad():
            logits1_i = self.m1(x_i_eval)
            logits1_j = self.m1(x_j_eval)

        # per-sample CE losses
        ell0_i = F.cross_entropy(logits0_i, y_i_eval, reduction="none")
        ell0_j = F.cross_entropy(logits0_j, y_j_eval, reduction="none")
        ell1_i = F.cross_entropy(logits1_i, y_i_eval, reduction="none")
        ell1_j = F.cross_entropy(logits1_j, y_j_eval, reduction="none")

        # scores: higher = more member-like
        s_i = ell1_i - ell0_i
        s_j = ell1_j - ell0_j

        # margin: member − non-member
        #margin = s_i.mean() - s_j.mean()
        #f_mia = F.relu(margin)

        return s_i.mean()   # try to run with the same setting Akshy paper. 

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
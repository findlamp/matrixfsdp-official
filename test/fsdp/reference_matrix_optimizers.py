"""Compact reference whole-matrix optimizers (Shampoo, SOAP) for the generality demo.

The point of these is NOT to be production-tuned optimizers; it is to demonstrate that
MatrixFSDP's owner placement is *optimizer-agnostic*. Because owner placement makes each 2D
matrix whole on its owner rank, a plain **single-device** matrix optimizer runs there with no
gather -- no distributed variant is needed. These standard, self-contained implementations are
plugged in via ``MixedMuonAdamWOptimizer(..., matrix_optimizer_cls=Shampoo)``.

Both keep preconditioner / eigenbasis state in float32 for numerical stability (the matmuls
and eigendecompositions are ill-conditioned in bf16), while applying the update in the
parameter dtype. Non-2D params should be routed to AdamW (these only handle 2D).
"""
from __future__ import annotations

import torch


def _inv_root(mat: torch.Tensor, root: int) -> torch.Tensor:
    """Symmetric-PSD inverse p-th root: A^{-1/root} via eigendecomposition (float32)."""
    a = mat.float()
    a = 0.5 * (a + a.t())
    evals, evecs = torch.linalg.eigh(a)
    evals = evals.clamp_min(1e-12)
    return (evecs * evals.pow(-1.0 / root)) @ evecs.t()


def _eigvecs(mat: torch.Tensor) -> torch.Tensor:
    """Eigenvectors of a symmetric matrix (float32, ascending eigenvalue order)."""
    a = mat.float()
    a = 0.5 * (a + a.t())
    _, evecs = torch.linalg.eigh(a)
    return evecs


class Shampoo(torch.optim.Optimizer):
    """Full-matrix Shampoo (no blocking/grafting): L,R preconditioners + inverse 4th root."""

    def __init__(self, params, lr=1e-3, momentum=0.9, weight_decay=0.0, epsilon=1e-4, update_freq=1):
        super().__init__(
            params,
            dict(lr=lr, momentum=momentum, weight_decay=weight_decay, epsilon=epsilon, update_freq=update_freq),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            eps, freq = group["epsilon"], group["update_freq"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:  # only 2D; non-2D should be routed to AdamW
                    p.add_(g, alpha=-lr)
                    continue
                st = self.state[p]
                m, n = g.shape
                if not st:
                    st["step"] = 0
                    st["L"] = eps * torch.eye(m, device=g.device, dtype=torch.float32)
                    st["R"] = eps * torch.eye(n, device=g.device, dtype=torch.float32)
                    if mom:
                        st["momentum"] = torch.zeros_like(g, dtype=torch.float32)
                st["step"] += 1
                g32 = g.float()
                st["L"].add_(g32 @ g32.t())
                st["R"].add_(g32.t() @ g32)
                if (st["step"] - 1) % freq == 0:
                    st["Li"] = _inv_root(st["L"], 4)
                    st["Ri"] = _inv_root(st["R"], 4)
                pre = st["Li"] @ g32 @ st["Ri"]
                if mom:
                    buf = st["momentum"]
                    buf.mul_(mom).add_(pre)
                    pre = buf
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(pre.to(p.dtype), alpha=-lr)
        return loss


class SOAP(torch.optim.Optimizer):
    """SOAP: run Adam in the eigenbasis of the Shampoo preconditioners. Compact reference --
    the eigenbasis is computed once after a short warmup and frozen (no periodic refresh/blocking)."""

    def __init__(self, params, lr=1e-3, betas=(0.95, 0.95), eps=1e-8, weight_decay=0.0,
                 precond_freq=10, shampoo_eps=1e-4):
        super().__init__(
            params,
            dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                 precond_freq=precond_freq, shampoo_eps=shampoo_eps),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            freq, seps = group["precond_freq"], group["shampoo_eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    p.add_(g, alpha=-lr)
                    continue
                st = self.state[p]
                m, n = g.shape
                if not st:
                    st["step"] = 0
                    st["L"] = seps * torch.eye(m, device=g.device, dtype=torch.float32)
                    st["R"] = seps * torch.eye(n, device=g.device, dtype=torch.float32)
                    st["QL"] = torch.eye(m, device=g.device, dtype=torch.float32)
                    st["QR"] = torch.eye(n, device=g.device, dtype=torch.float32)
                    st["exp_avg"] = torch.zeros(m, n, device=g.device, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros(m, n, device=g.device, dtype=torch.float32)
                st["step"] += 1
                t = st["step"]
                g32 = g.float()
                st["L"].add_(g32 @ g32.t())
                st["R"].add_(g32.t() @ g32)
                if t == freq:
                    # Compute the Shampoo eigenbasis once after a short warmup, then freeze it.
                    # (Adam runs in a fixed eigenbasis -- avoids the ill-defined cross-basis
                    # rotation of the per-coordinate second moment. A production SOAP refreshes
                    # the basis periodically; this reference keeps it fixed for simplicity.)
                    st["QL"], st["QR"] = _eigvecs(st["L"]), _eigvecs(st["R"])
                    st["exp_avg"].zero_()
                    st["exp_avg_sq"].zero_()
                ql, qr = st["QL"], st["QR"]
                gr = ql.t() @ g32 @ qr  # gradient in eigenbasis
                ea, eas = st["exp_avg"], st["exp_avg_sq"]
                ea.mul_(b1).add_(gr, alpha=1 - b1)
                eas.mul_(b2).addcmul_(gr, gr, value=1 - b2)
                denom = (eas / (1 - b2 ** t)).sqrt_().add_(eps)
                ur = (ea / (1 - b1 ** t)) / denom  # Adam step in eigenbasis
                u = ql @ ur @ qr.t()               # rotate update back
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(u.to(p.dtype), alpha=-lr)
        return loss

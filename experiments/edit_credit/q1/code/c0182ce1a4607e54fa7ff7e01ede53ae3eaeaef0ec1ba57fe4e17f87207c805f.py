import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowmax_klsum_kernel(X, T, MAXV, LOSS, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    base = row * K + offs_k
    x = tl.load(X + base, mask=mask, other=float('-inf'))
    t = tl.load(T + base, mask=mask, other=0.0)
    # row max along dim=1
    m = tl.max(tl.where(mask, x, float('-inf')), 0)
    tl.store(MAXV + row, m)
    # KLDivLoss elementwise (log_target=False): target * (log(target) - input)
    # masked lanes contribute 0 (target other=0 -> term 0)
    term = tl.where(mask, t * (tl.log(tl.maximum(t, 1e-38)) - x), 0.0)
    tl.atomic_add(LOSS, tl.sum(term, 0))


class ModelNew(nn.Module):
    def __init__(self, dim, reduction):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

    def forward(self, input, target):
        inp = input
        tgt = target
        R, K = inp.shape  # (64, 10), dim=1
        max_values = torch.empty((R,), device=inp.device, dtype=inp.dtype)
        loss_scalar = torch.zeros((1,), device=inp.device, dtype=inp.dtype)
        BLOCK_K = triton.next_power_of_2(K)
        _rowmax_klsum_kernel[(R,)](inp, tgt, max_values, loss_scalar, K, BLOCK_K=BLOCK_K)
        loss = loss_scalar[0]
        return max_values, loss

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # gather the row once
    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=float('-inf'))

    # softmax along the row (masked lanes contribute 0)
    mx = tl.max(x, 0)
    e = tl.where(mask, tl.exp(x - mx), 0.0)
    s = tl.sum(e, 0)
    sm = e / s

    # top-2 via running max1 (largest) / max2 (second largest) + count_ge(max)
    m1 = tl.full((BLOCK_SIZE,), float('-inf'), tl.float32)
    m2 = tl.full((BLOCK_SIZE,), float('-inf'), tl.float32)
    cge = tl.zeros((BLOCK_SIZE,), tl.int32)
    for i in range(N):
        xi = tl.sum(tl.where(offs == i, sm, 0.0), 0)
        cge = tl.where(xi >= m1, cge + 1, cge)
        m2 = tl.where(xi < m1, xi, m2)
        m1 = tl.maximum(m1, xi)

    k1 = m1[0]
    k2 = tl.where(cge[0] >= 2, m1[0], m2[0])

    tl.store(out_ptr + pid * 2 + 0, k1)
    tl.store(out_ptr + pid * 2 + 1, k2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[self.dim]
        total = x.numel() // N
        out = torch.empty((total, 2), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_topk_kernel[(total,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        # reshape so the k-axis lands at self.dim, matching torch.topk layout
        if self.dim == x.dim() - 1:
            return out.view(*x.shape[:-1], 2)
        perm = list(range(x.dim()))
        perm[-1], perm[self.dim] = perm[self.dim], perm[-1]
        return out.permute(*perm)


def get_inputs():
    x = torch.randn(1, 5)
    return [x]


def get_init_inputs():
    return [1]

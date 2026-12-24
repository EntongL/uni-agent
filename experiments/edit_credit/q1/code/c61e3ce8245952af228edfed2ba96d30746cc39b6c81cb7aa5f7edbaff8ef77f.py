import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + pid * N + offs, mask=mask, other=float('-inf'))

    # softmax along the row
    mx = tl.max(x, 0)
    e = tl.exp(x - mx)
    s = tl.sum(e, 0)
    sm = e / s

    # running max1 (largest) / max2 (second largest) with duplicate counting
    neg_inf = float('-inf')
    m1 = neg_inf
    m2 = neg_inf
    c1 = tl.zeros((), dtype=tl.int32)
    c2 = tl.zeros((), dtype=tl.int32)
    for i in range(N):
        xi = tl.sum(tl.where(offs == i, sm, 0.0), 0)
        ge1 = xi >= m1
        c1 = tl.where(ge1, c1 + 1, c1)
        m1 = tl.where(ge1, xi, m1)
        lt1 = xi < m1
        m2 = tl.where(lt1, xi, m2)

    # k=2: if >=2 elements equal the max, both are the max, else (m1, m2)
    k1 = m1
    k2 = tl.where(c1 >= 2, m1, m2)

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
        # reshape back to (..., 2, ...) with the k-axis at self.dim
        if self.dim == x.dim() - 1:
            return out.view(*x.shape[:-1], 2)
        perm = list(range(x.dim()))
        perm[-1], perm[self.dim] = perm[self.dim], perm[-1]
        return out.permute(*perm).contiguous()


def get_inputs():
    x = torch.randn(1, 5)
    return [x]


def get_init_inputs():
    return [1]

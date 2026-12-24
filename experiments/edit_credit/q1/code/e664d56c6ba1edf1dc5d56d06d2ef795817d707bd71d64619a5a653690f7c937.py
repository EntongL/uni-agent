import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(X, Out, N, LEN, OUT_LEN, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.arange(0, BLOCK)
    base = pid * N * LEN
    total = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
    for i in range(0, N):
        offs = base + i * LEN + n
        mask = n < LEN
        total += tl.load(X + offs, mask=mask, other=0.0)
    s = tl.sum(total)
    result = tl.where(s > 0, s, s * 0.01)
    out_mask = n < OUT_LEN
    tl.store(Out + pid * OUT_LEN + n, tl.full([BLOCK], result, dtype=X.dtype.element_ty), mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        batch = shape[0]
        n_dim = shape[1]
        flat = x.reshape(batch, n_dim, -1)
        length = flat.shape[2]
        out_len = shape[2] * shape[3]
        out = torch.empty((batch, 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(length))
        _sum_leaky_relu_kernel[(batch,)](flat, out, n_dim, length, out_len, BLOCK=BLOCK)
        return out

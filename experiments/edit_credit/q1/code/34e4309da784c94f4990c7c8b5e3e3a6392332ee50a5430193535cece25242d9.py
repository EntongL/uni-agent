import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(X, Out, N, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
    for i in range(0, N):
        offs = i * H * W + n
        mask = n < H * W
        total += tl.load(X + offs, mask=mask, other=0.0)
    result = tl.where(total > 0, total, total * 0.01)
    out_offs = pid * BLOCK + n
    tl.store(Out + out_offs, result, mask=n < 1)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        batch = shape[0]
        n_dim = shape[1]
        rest = x.reshape(batch, n_dim, -1)
        h = rest.shape[2]
        out = torch.empty((batch, 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(h))
        _sum_leaky_relu_kernel[(batch,)](rest, out, n_dim, h, h, BLOCK=BLOCK)
        return out

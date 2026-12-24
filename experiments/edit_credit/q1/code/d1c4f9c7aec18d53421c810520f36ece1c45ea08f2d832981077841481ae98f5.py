import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, M, N, DIAG_LEN, BLOCK_SIZE: tl.constexpr):
    # single program computes mean of diagonal elements of X (M x N)
    base = tl.program_id(0)  # always 0
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIAG_LEN
    # diagonal element (i, i), linear index i * N + i
    idx = offs * N + offs
    x = tl.load(X + idx, mask=mask)
    s = tl.sum(tl.where(mask, x, 0.0))
    mean = s / DIAG_LEN
    tl.store(OUT + base, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x2 = x.contiguous()
        M = x2.shape[0]
        N = x2.shape[1]
        diag_len = min(M, N)
        out = torch.empty((), device=x2.device, dtype=x2.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, diag_len))
        _diag_mean_kernel[(1,)](x2, out, M, N, diag_len, BLOCK_SIZE=BLOCK_SIZE)
        return out

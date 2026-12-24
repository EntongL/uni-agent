import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_dim1_sigmoid_kernel(x_ptr, out_ptr, M, R, K, N,
                             CB: tl.constexpr, RB: tl.constexpr):
    # Reduce max over dim=1 (size R) of x[M, R, K, N], then sigmoid.
    # Fixed grid of 256 programs; each loops over (m, n) column tiles.
    # out layout: [M, 1, K, N]
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    cb = tl.arange(0, CB)
    rb = tl.arange(0, RB)
    total = M * N
    for tile in range(pid, total, NPROG):
        m = tile // N
        n = tile % N
        base = x_ptr + m * (R * K * N) + n + rb[:, None] * (K * N) + cb[None, :]
        v = tl.load(base)
        mx = tl.max(v, 0)
        sig = 1.0 / (1.0 + tl.exp(-mx))
        obase = out_ptr + m * (K * N) + n + cb
        tl.store(obase, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, R, K, N = x.shape
        out = torch.empty((M, 1, K, N), dtype=x.dtype, device=x.device)
        CB = 32
        RB = min(128, triton.next_power_of_2(R))
        grid = (256,)
        _max_dim1_sigmoid_kernel[grid](x, out, M, R, K, N, CB, RB)
        return out

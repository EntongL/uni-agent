import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_dim1_sigmoid_kernel(x_ptr, out_ptr, M, R, K, N, CB):
    # Each program handles one (m, n) column, reducing over dim=1 (size R)
    # with a block of CB values along dim=3 (N).
    # x layout: [M, R, K, N] contiguous
    # out layout: [M, 1, K, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = tl.arange(0, R)
    cb = tl.arange(0, CB)
    base = x_ptr + pid_m * (R * K * N) + pid_n + offs[:, None] * (K * N) + cb[None, :]
    vals = tl.load(base)
    mx = tl.max(vals, 0)
    sig = 1.0 / (1.0 + tl.exp(-mx))
    obase = out_ptr + pid_m * (K * N) + pid_n + cb
    tl.store(obase, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, R, K, N = x.shape
        out = torch.empty((M, 1, K, N), dtype=x.dtype, device=x.device)
        CB = min(1024, triton.next_power_of_2(N))
        grid = (M, N)
        _max_dim1_sigmoid_kernel[grid](x, out, M, R, K, N, CB)
        return out

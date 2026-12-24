import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_dim1_sigmoid_kernel(x_ptr, out_ptr, M, R, K, N,
                             CB: tl.constexpr, RB: tl.constexpr):
    # Reduce max over dim=1 (size R) of x[M, R, K, N], then sigmoid.
    # Each program handles one (m, n) column over a block of CB values along dim=3.
    # out layout: [M, 1, K, N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_c = tl.program_id(2)
    cb = tl.arange(0, CB)
    rb = tl.arange(0, RB)
    # full row tile for this column block (n fixed, cb varies)
    base = x_ptr + pid_m * (R * K * N) + pid_n + rb[:, None] * (K * N) + (pid_c * CB + cb)[None, :]
    v = tl.load(base)
    mx = tl.max(v, 0)
    sig = 1.0 / (1.0 + tl.exp(-mx))
    obase = out_ptr + pid_m * (K * N) + pid_n + pid_c * CB + cb
    tl.store(obase, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, R, K, N = x.shape
        out = torch.empty((M, 1, K, N), dtype=x.dtype, device=x.device)
        CB = min(32, triton.next_power_of_2(N))
        RB = min(128, triton.next_power_of_2(R))
        nc = triton.cdiv(N, CB)
        grid = (M, N, nc)
        _max_dim1_sigmoid_kernel[grid](x, out, M, R, K, N, CB, RB)
        return out

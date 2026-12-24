import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, out_ptr, M, R, K, N):
    pid = tl.program_id(0)
    NPROG = tl.num_programs(0)
    total = M * N
    for tile in range(pid, total, NPROG):
        m = tile // N
        n = tile % N
        v = tl.load(x_ptr + m * (R * K * N) + n)
        sig = 1.0 / (1.0 + tl.exp(-v))
        tl.store(out_ptr + m * (K * N) + n, sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, R, K, N = x.shape
        out = torch.empty((M, 1, K, N), dtype=x.dtype, device=x.device)
        _probe_kernel[(256,)](x, out, M, R, K, N)
        return out

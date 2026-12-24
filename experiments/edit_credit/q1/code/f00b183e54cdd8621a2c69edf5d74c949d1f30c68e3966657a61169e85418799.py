import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(T, OUT, threshold_ptr, N,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)

    th = tl.load(threshold_ptr)

    # rot90 k=1 dims=(1,2): out[n, m, k] = mask[n, N-1-k, m]
    # tile index a = (n, m) maps to source (j, i) = (N-1-m, n)
    src_j = (N - 1) - offs_m[:, None]
    src_i = offs_n[None, :]
    src_off = pid * N * N + src_j * N + src_i
    v = tl.load(T + src_off)
    mask = (v > th)

    dst_off = pid * N * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(OUT + dst_off, mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        B, N, M, K = t.shape
        th = torch.as_tensor(float(threshold), dtype=t.dtype)
        out = torch.empty_like(t)
        Nt = t.contiguous()
        grid = (B,)
        _gt_rot90_kernel[grid](Nt, out, th, N,
                               BLOCK_N=N, BLOCK_M=N)
        return out

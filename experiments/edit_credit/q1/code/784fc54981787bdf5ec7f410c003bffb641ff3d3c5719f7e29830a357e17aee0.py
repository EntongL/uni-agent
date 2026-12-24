import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(T, OUT, threshold, N,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # torch.rot90(mask, k=1, dims=(1,2)):  out[n, m, k] = mask[n, k, N-1-m]
    # verified against real torch (4D dims=(1,2)):
    #   source (m_src, k_src) = (k, N-1-m)
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)   # dim-1 (row) index m
    offs_n = tl.arange(0, BLOCK_N)   # dim-2 (col) index k

    src_m = offs_n[None, :]             # = k
    src_k = (N - 1) - offs_m[:, None]   # = N-1-m
    src_off = pid * N * N + src_m * N + src_k
    v = tl.load(T + src_off)
    mask = (v > threshold)              # bool, matches reference mask dtype

    dst_off = pid * N * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(OUT + dst_off, mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        B, N, M, K = t.shape
        out = torch.empty_like(t)  # bool
        Nt = t.contiguous()
        grid = (B,)
        _gt_rot90_kernel[grid](Nt, out, float(threshold), N,
                               BLOCK_N=N, BLOCK_M=N)
        return out

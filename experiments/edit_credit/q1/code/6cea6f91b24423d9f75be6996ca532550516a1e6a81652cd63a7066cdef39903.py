import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(T, OUT, threshold, N,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)   # dim-1 (row) index m
    offs_n = tl.arange(0, BLOCK_N)   # dim-2 (col) index k

    # torch.rot90(mask, k=1, dims=(1,2)):  out[n, m, k] = mask[n, k, N-1-m]
    # => source (m_src, k_src) = (k, N-1-m) = (n, N-1-m)
    src_m = offs_n[None, :]             # = k
    src_k = (N - 1) - offs_m[:, None]   # = N-1-m
    src_off = pid * N * N + src_m * N + src_k
    v = tl.load(T + src_off)
    mask = (v > threshold).to(tl.int32)  # numeric 0/1

    dst_off = pid * N * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(OUT + dst_off, mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        B, N, M, K = t.shape
        out = torch.empty((B, N, M, K), dtype=torch.int32, device=t.device)
        Nt = t.contiguous()
        grid = (B,)
        _gt_rot90_kernel[grid](Nt, out, float(threshold), N,
                               BLOCK_N=N, BLOCK_M=N)
        return out

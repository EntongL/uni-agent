import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(X, IDX, SRC, OUT,
                             M, N, K,
                             BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_n = offs_n < N

    x_ptrs = X + pid_m * N + offs_n
    x = tl.load(x_ptrs, mask=mask_n, other=0.0)
    sp = tl.log1p(tl.exp(x))

    # scatter: for each k, out[m, idx[m,k]] = src[m,k]
    idx_ptrs = IDX + pid_m * K + offs_k
    src_ptrs = SRC + pid_m * K + offs_k
    for k in tl.static_range(BLOCK_K):
        idx = tl.load(IDX + pid_m * K + k)
        srcv = tl.load(SRC + pid_m * K + k)
        match = (offs_n == idx) & mask_n
        sp = tl.where(match, srcv, sp)

    out_ptrs = OUT + pid_m * N + offs_n
    tl.store(out_ptrs, sp, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        M, N = x.shape
        K = self.num_classes
        out = torch.empty_like(x)
        BLOCK_N = 128
        BLOCK_K = max(1, triton.next_power_of_2(K))
        grid = (M, triton.cdiv(N, BLOCK_N))
        _softplus_scatter_kernel[grid](x, indices, src, out, M, N, K,
                                       BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out

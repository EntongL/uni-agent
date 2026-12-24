import torch
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_hardtanh_kernel(X, OUT,
                                 M, N,
                                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask2d, other=0.0)
    # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
    hs = x / 6.0 + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)
    # hardtanh with min_val=1, max_val=6: clamp(hs, 1, 6)
    ht = tl.maximum(tl.minimum(hs, 6.0), 1.0)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, ht, mask=mask2d)


@triton.jit
def _logsumexp_kernel(IN, OUT,
                      M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    # Two-pass logsumexp: first find max, then compute sum(exp(x - max))
    # Pass 1: find row max
    row_max = tl.full((BLOCK_M,), float('-inf'), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        mask2d = mask_m[:, None] & mask_n[None, :]
        in_ptrs = IN + offs_m[:, None] * N + offs_n[None, :]
        x = tl.load(in_ptrs, mask=mask2d, other=float('-inf'))
        tile_max = tl.max(x, axis=1)
        row_max = tl.maximum(row_max, tile_max)
    # Pass 2: compute sum(exp(x - row_max))
    row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        mask2d = mask_m[:, None] & mask_n[None, :]
        in_ptrs = IN + offs_m[:, None] * N + offs_n[None, :]
        x = tl.load(in_ptrs, mask=mask2d, other=float('-inf'))
        # exp(-inf - max) = 0, which is correct for masked elements
        row_sum += tl.sum(tl.exp(x - row_max[:, None]), axis=1)
    result = row_max + tl.log(row_sum)
    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, result, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6
        self.M = size[0]
        self.N = size[1]

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        # Step 1+2: fused hardsigmoid + hardtanh
        ht_buf = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 64
        grid_elem = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _hardsigmoid_hardtanh_kernel[grid_elem](x, ht_buf, M, N,
                                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        # Step 3: logsumexp along dim=1
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        BLOCK_M_LSE = 16
        BLOCK_N_LSE = 128
        grid_lse = (triton.cdiv(M, BLOCK_M_LSE),)
        _logsumexp_kernel[grid_lse](ht_buf, out, M, N,
                                    BLOCK_M=BLOCK_M_LSE, BLOCK_N=BLOCK_N_LSE)
        return out

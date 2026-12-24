import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, M, N, K, fill_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK)
    num_n = tl.cdiv(N, BLOCK)
    num_k = tl.cdiv(K, BLOCK)
    total = num_m * num_n * num_k
    # loop tiles with tl.num_programs(0)
    for i in range(pid, total, tl.num_programs(0)):
        km = i // (num_n * num_k)
        rem = i % (num_n * num_k)
        kn = rem // num_k
        kk = rem % num_k
        offs_m = km * BLOCK + tl.arange(0, BLOCK)
        offs_n = kn * BLOCK + tl.arange(0, BLOCK)
        offs_k = kk * BLOCK + tl.arange(0, BLOCK)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_k = offs_k < K
        mask = mask_m[:, None, None] & mask_n[None, :, None] & mask_k[None, None, :]
        ptr = X + offs_m[:, None, None] * (N * K) + offs_n[None, :, None] * K + offs_k[None, None, :]
        vals = tl.load(ptr, mask=mask, other=0.0)
        vals = tl.where(vals == 0, fill_value, vals)
        tl.store(Out + offs_m[:, None, None] * (N * K) + offs_n[None, :, None] * K + offs_k[None, None, :],
                 vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        M, N, K = x.shape
        BLOCK = 64
        grid = (256,)
        _masked_fill_kernel[grid](x, out, M, N, K, self.fill_value, BLOCK=BLOCK)
        return out

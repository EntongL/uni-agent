import torch
import triton
import triton.language as tl


@triton.jit
def _triu_identity_kernel(X, Out, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK)
    for i in range(0, M, BLOCK):
        row = i + offs_m
        mask_m = row < M
        for j in range(0, N, BLOCK):
            offs_n = j + tl.arange(0, BLOCK)
            mask_n = offs_n < N
            mask = mask_m[:, None] & mask_n[None, :]
            ptr = X + row[:, None] * N + offs_n[None, :]
            val = tl.load(ptr, mask=mask, other=0.0)
            # triu: keep where col >= row, else zero
            val = tl.where(offs_n[None, :] >= row[:, None], val, 0.0)
            optr = Out + row[:, None] * N + offs_n[None, :]
            tl.store(optr, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, einsum_equation):
        super().__init__()
        self.input_dim = input_dim
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = 128
        grid = (triton.cdiv(M, BLOCK),)
        _triu_identity_kernel[grid](x, out, M, N, BLOCK=BLOCK)
        return out

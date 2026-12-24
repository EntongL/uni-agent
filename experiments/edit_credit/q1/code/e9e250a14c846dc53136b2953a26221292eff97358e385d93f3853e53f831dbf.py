import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_dim2(x_ptr, out_ptr, A, B, C,
                           BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr):
    # x (A, B, C), sum over C -> (A, B), softmax over B (last dim), tril
    pid = tl.program_id(0)
    a = pid // B
    b = pid % B
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    offs_b = tl.arange(0, BLOCK_B)
    mask_b = offs_b < B
    tile = tl.load(x_ptr + (a * B + offs_b[:, None]) * C + offs_c[None, :],
                   mask=mask_b[:, None] & mask_c[None, :], other=0.0)
    row_sum = tl.sum(tile, axis=1)  # (BLOCK_B,)
    row_max = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - row_max)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    # tril on (A, B) output: keep where row >= col, i.e. a >= offs_b
    y = tl.where(offs_b <= a, y, 0.0)
    tl.store(out_ptr + a * B + offs_b, y, mask=mask_b)


@triton.jit
def _sum_softmax_tril_dim1(x_ptr, out_ptr, A, B, C,
                           BLOCK_B: tl.constexpr, BLOCK_C: tl.constexpr):
    # x (A, B, C), sum over B -> (A, C), softmax over C (last dim), tril
    pid = tl.program_id(0)
    a = pid // C
    c = pid % C
    offs_b = tl.arange(0, BLOCK_B)
    mask_b = offs_b < B
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    row_tile = tl.load(x_ptr + (a * B + offs_b[:, None]) * C + offs_c[None, :],
                       mask=mask_b[:, None] & mask_c[None, :], other=0.0)
    row_sum = tl.sum(row_tile, axis=0)  # (BLOCK_C,)
    row_max = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - row_max)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    # tril on (A, C) output: keep where row >= col, i.e. a >= offs_c
    y = tl.where(offs_c <= a, y, 0.0)
    tl.store(out_ptr + a * C + offs_c, y, mask=mask_c)


@triton.jit
def _sum_softmax_tril_dim0(x_ptr, out_ptr, A, B, C,
                           BLOCK_A: tl.constexpr, BLOCK_C: tl.constexpr):
    # x (A, B, C), sum over A -> (B, C), softmax over C (last dim), tril
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    offs_a = tl.arange(0, BLOCK_A)
    mask_a = offs_a < A
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    row_tile = tl.load(x_ptr + (offs_a[:, None] * B + b) * C + offs_c[None, :],
                       mask=mask_a[:, None] & mask_c[None, :], other=0.0)
    row_sum = tl.sum(row_tile, axis=0)  # (BLOCK_C,)
    row_max = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - row_max)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    # tril on (B, C) output: keep where row >= col, i.e. b >= offs_c
    y = tl.where(offs_c <= b, y, 0.0)
    tl.store(out_ptr + b * C + offs_c, y, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        A, B, C = x.shape
        sd = self.num_dims
        if sd == 2:
            out = torch.empty((A, B), dtype=x.dtype, device=x.device)
            _sum_softmax_tril_dim2[(A * B,)](x, out, A, B, C, BLOCK_B=32, BLOCK_C=64)
        elif sd == 1:
            out = torch.empty((A, C), dtype=x.dtype, device=x.device)
            _sum_softmax_tril_dim1[(A * C,)](x, out, A, B, C, BLOCK_B=32, BLOCK_C=64)
        else:
            out = torch.empty((B, C), dtype=x.dtype, device=x.device)
            _sum_softmax_tril_dim0[(B * C,)](x, out, A, B, C, BLOCK_A=16, BLOCK_C=64)
        return out

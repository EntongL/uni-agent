import torch
import triton
import triton.language as tl


@triton.jit
def _fused_sum_softmax_tril_kernel(x_ptr, out_ptr,
                                   A, B, C,
                                   SUM_DIM,
                                   BLOCK_B: tl.constexpr,
                                   BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)

    if SUM_DIM == 2:
        # sum over C -> result (A, B), softmax over B, tril
        a = pid // B
        b = pid % B
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_b = tl.arange(0, BLOCK_B)
        mask_b = offs_b < B
        tile = tl.load(x_ptr + (a * B + offs_b[:, None]) * C + offs_c[None, :],
                       mask=mask_b[:, None] & mask_c[None, :], other=0.0)
        row_sum = tl.sum(tile, axis=1)
        row_max = tl.max(row_sum, axis=0)
        exp = tl.exp(row_sum - row_max)
        denom = tl.sum(exp, axis=0)
        y = exp / denom
        y = tl.where(offs_b <= b, y, 0.0)
        tl.store(out_ptr + a * B + offs_b, y, mask=mask_b)

    elif SUM_DIM == 1:
        # sum over B -> result (A, C), softmax over C, tril
        a = pid // C
        c = pid % C
        offs_b = tl.arange(0, BLOCK_B)
        mask_b = offs_b < B
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        row_tile = tl.load(x_ptr + (a * B + offs_b[:, None]) * C + offs_c[None, :],
                           mask=mask_b[:, None] & mask_c[None, :], other=0.0)
        row_sum = tl.sum(row_tile, axis=0)
        row_max = tl.max(row_sum, axis=0)
        exp = tl.exp(row_sum - row_max)
        denom = tl.sum(exp, axis=0)
        y = exp / denom
        y = tl.where(offs_c <= c, y, 0.0)
        tl.store(out_ptr + a * C + offs_c, y, mask=mask_c)

    else:
        # SUM_DIM == 0: sum over A -> result (B, C), softmax over C, tril
        b = pid // C
        c = pid % C
        offs_a = tl.arange(0, BLOCK_B)
        mask_a = offs_a < A
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        row_tile = tl.load(x_ptr + (offs_a[:, None] * B + b) * C + offs_c[None, :],
                           mask=mask_a[:, None] & mask_c[None, :], other=0.0)
        row_sum = tl.sum(row_tile, axis=0)
        row_max = tl.max(row_sum, axis=0)
        exp = tl.exp(row_sum - row_max)
        denom = tl.sum(exp, axis=0)
        y = exp / denom
        y = tl.where(offs_c <= c, y, 0.0)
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
            grid = (A * B,)
        elif sd == 1:
            out = torch.empty((A, C), dtype=x.dtype, device=x.device)
            grid = (A * C,)
        else:
            out = torch.empty((B, C), dtype=x.dtype, device=x.device)
            grid = (B * C,)
        _fused_sum_softmax_tril_kernel[grid](x, out, A, B, C, sd,
                                             BLOCK_B=32, BLOCK_C=64)
        return out

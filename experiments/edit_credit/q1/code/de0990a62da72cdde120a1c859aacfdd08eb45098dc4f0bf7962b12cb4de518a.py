import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(X, Out,
                         stride_row,
                         N: tl.constexpr,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * stride_row
    # First pass: max over the row (numerical stability)
    m = -float("inf")
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=-float("inf"))
        m = tl.maximum(m, tl.max(vals, axis=0))
    # Second pass: sum of exp(x - m)
    l = 0.0
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=-float("inf"))
        e = tl.exp(vals - m)
        l = l + tl.sum(e, axis=0)
    # Third pass: write exp(x - m) / l
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=-float("inf"))
        s = tl.exp(vals - m) / l
        tl.store(Out + row * stride_row + idx, s, mask=mask)


@triton.jit
def _sum_rows_kernel(S, Out,
                     stride_row,
                     N: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    s_ptr = S + row * stride_row
    acc = 0.0
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(s_ptr + idx, mask=mask, other=0.0)
        acc = acc + tl.sum(vals, axis=0)
    tl.store(Out + row, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        # x: (B, C, H, W). softmax over dim=1 (C), sum over dim=1 (C).
        B = orig_shape[0]
        C = orig_shape[1]
        HW = 1
        for d in orig_shape[2:]:
            HW *= d
        x2 = x.reshape(B, C, HW)
        # flatten trailing so each "row" = (B*HW) and columns = C
        x_flat = x2.permute(0, 2, 1).reshape(B * HW, C)
        x_flat = x_flat.contiguous()

        softmax_out = torch.empty_like(x_flat)
        BLOCK = 1024
        grid = (x_flat.shape[0],)
        _softmax_sum_kernel[grid](x_flat, softmax_out, x_flat.stride(0), C, BLOCK)

        result = torch.empty(B * HW, dtype=x_flat.dtype, device=x_flat.device)
        _sum_rows_kernel[grid](softmax_out, result, softmax_out.stride(0), C, BLOCK)

        # result: (B*HW) -> (B, HW) -> (B, H, W)
        result = result.reshape(B, *orig_shape[2:])
        return result

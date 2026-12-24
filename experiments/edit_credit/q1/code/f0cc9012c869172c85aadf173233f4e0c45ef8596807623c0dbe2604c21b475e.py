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
    m = tl.full([], float("-inf"), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(vals, axis=None))
    # Second pass: sum of exp(x - m)
    l = tl.full([], 0.0, dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=float("-inf")).to(tl.float32)
        l = l + tl.sum(tl.exp(vals - m), axis=None)
    # Third pass: write exp(x - m) / l
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=float("-inf")).to(tl.float32)
        s = tl.exp(vals - m) / l
        tl.store(Out + row * stride_row + idx, s.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _sum_rows_kernel(S, Out,
                     stride_row,
                     N: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    s_ptr = S + row * stride_row
    acc = tl.full([], 0.0, dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(s_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc = acc + tl.sum(vals, axis=None)
    tl.store(Out + row, acc.to(Out.dtype.element_ty))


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
        # flatten so each "row" = (B*HW) and columns = C
        x_flat = x2.permute(0, 2, 1).reshape(B * HW, C).contiguous()

        softmax_out = torch.empty_like(x_flat)
        BLOCK = 1024
        grid = (x_flat.shape[0],)
        _softmax_sum_kernel[grid](x_flat, softmax_out, x_flat.stride(0), C, BLOCK)

        result = torch.empty(B * HW, dtype=x_flat.dtype, device=x_flat.device)
        _sum_rows_kernel[grid](softmax_out, result, softmax_out.stride(0), C, BLOCK)

        result = result.reshape(B, *orig_shape[2:])
        return result

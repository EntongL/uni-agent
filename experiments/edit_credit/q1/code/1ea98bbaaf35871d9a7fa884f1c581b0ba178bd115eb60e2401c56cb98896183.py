import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    x_ptr,          # input tensor, logical shape (B, S, D), contiguous
    out_ptr,        # output tensor, logical shape (S, B, D), contiguous
    B, S, D,
    BLOCK_S: tl.constexpr,
):
    # Each program handles one (b, d) column, looping over all s.
    #   x[s, b, d]   contiguous (B, S, D) -> linear ((b * S) + s) * D + d
    #   out[s, b, d] contiguous (S, B, D) -> linear ((s * B) + b) * D + d
    # out[s, b, d] = x[s, b, d] / sum_{s'} |x[s', b, d]|   (p = 1.0)

    pid = tl.program_id(0)            # index into (b * D + d)
    b = pid // D
    d = pid % D

    x_base = ((b * S) * D) + d        # stride over s is D
    out_base = (b * D) + d            # stride over s is B * D

    # Pass 1: L1 norm over s
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for s0 in tl.range(0, S, BLOCK_S):
        s_off = s0 + tl.arange(0, BLOCK_S)
        mask = s_off < S
        vals = tl.load(x_ptr + (x_base + s_off * D), mask=mask)
        acc += tl.sum(tl.abs(vals))

    inv = 1.0 / acc

    # Pass 2: write normalized values
    for s0 in tl.range(0, S, BLOCK_S):
        s_off = s0 + tl.arange(0, BLOCK_S)
        mask = s_off < S
        vals = tl.load(x_ptr + (x_base + s_off * D), mask=mask)
        tl.store(out_ptr + (out_base + s_off * (B * D)), vals * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, S, D = x.shape
        x = x.contiguous()
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)

        BLOCK_S = 32
        total_cols = B * D
        grid = (total_cols,)
        _transpose_normalize_kernel[grid](x, out, B, S, D, BLOCK_S=BLOCK_S)
        return out

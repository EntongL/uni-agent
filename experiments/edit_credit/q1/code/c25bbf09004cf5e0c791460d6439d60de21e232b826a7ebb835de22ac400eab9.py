import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, OUTER, C, INNER, TOTAL, BLOCK_INNER: tl.constexpr):
    # X layout: [OUTER, C, INNER] contiguous (flattened from N-D).
    # out[o, i] = max_c gelu(relu(x[o, c, i]))
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_inner_blocks = tl.cdiv(INNER, BLOCK_INNER)
    total_blocks = OUTER * num_inner_blocks
    for idx in range(pid, total_blocks, num_progs):
        o = idx // num_inner_blocks
        ib = idx % num_inner_blocks
        inner_off = ib * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
        inner_mask = inner_off < INNER
        best = tl.full([BLOCK_INNER], -float('inf'), dtype=X.dtype.element_ty)
        for c in range(C):
            base = (o * C + c) * INNER + inner_off
            val = tl.load(X + base, mask=inner_mask, other=0.0)
            val = tl.maximum(val, 0.0)
            inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
            g = 0.5 * val * (1.0 + tl.math.tanh(inner))
            best = tl.maximum(best, g)
        tl.store(Out + o * INNER + inner_off, best, mask=inner_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        C = shape[1]
        OUTER = shape[0]
        INNER = 1
        for d in shape[2:]:
            INNER *= d
        out_shape = list(shape)
        out_shape[1] = 1
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK_INNER = 128
        grid = (256,)
        _relu_gelu_max_kernel[grid](x, out, OUTER, C, INNER, OUTER * C * INNER, BLOCK_INNER=BLOCK_INNER)
        return out

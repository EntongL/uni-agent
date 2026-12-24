import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, M, C, H, W, BLOCK_W: tl.constexpr):
    # X: [M, C, H, W] contiguous
    # out[m, 0, h, w] = max_c gelu(relu(x[m, c, h, w]))
    pid = tl.program_id(0)
    num_w_blocks = tl.cdiv(W, BLOCK_W)
    num_h = H
    num_mw = num_h * num_w_blocks
    m = pid // num_mw
    rem = pid % num_mw
    h = rem // num_w_blocks
    wb = rem % num_w_blocks
    w_off = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_off < W
    best = tl.full([BLOCK_W], -float('inf'), dtype=X.dtype.element_ty)
    for c in range(C):
        base = ((m * C + c) * H + h) * W + w_off
        val = tl.load(X + base, mask=w_mask, other=0.0)
        val = tl.maximum(val, 0.0)
        inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
        g = 0.5 * val * (1.0 + tl.math.tanh(inner))
        best = tl.maximum(best, g)
    out_base = (m * H + h) * W + w_off
    tl.store(Out + out_base, best, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, C, H, W = x.shape
        out = torch.empty((M, 1, H, W), dtype=x.dtype, device=x.device)
        BLOCK_W = 128
        grid = (M * H * ((W + BLOCK_W - 1) // BLOCK_W),)
        _relu_gelu_max_kernel[grid](x, out, M, C, H, W, BLOCK_W=BLOCK_W)
        return out

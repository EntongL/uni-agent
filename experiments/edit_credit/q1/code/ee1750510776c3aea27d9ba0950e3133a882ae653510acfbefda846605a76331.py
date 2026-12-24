import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Out, B: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    # X: [B, C, H, W], Out: [B, C, W]
    # reduce along dim 2 (H)
    # each program handles one (b, c, w) output element
    pid = tl.program_id(0)
    w = pid % W
    bc = pid // W
    c = bc % C
    b = bc // C
    # load H values along dim 2 for fixed (b, c, w)
    offs = tl.arange(0, H)
    # X[b, c, :, w] -> stride: X + ((b * C + c) * H + h) * W + w
    base = (b * C + c) * H * W + w
    vals = tl.load(X + base + offs * W)
    # mish
    softplus = tl.log(1.0 + tl.exp(vals))
    mish_vals = vals * tl.math.tanh(softplus)
    # product
    log_abs = tl.log(tl.abs(mish_vals))
    log_prod = tl.sum(log_abs)
    neg_count = tl.sum((mish_vals < 0).to(mish_vals.dtype))
    parity = neg_count - 2.0 * tl.math.floor(neg_count / 2.0)
    sign = 1.0 - 2.0 * parity
    result = sign * tl.exp(log_prod)
    tl.store(Out + (b * C + c) * W + w, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, W, dtype=x.dtype, device=x.device)
        total = B * C * W
        grid = (total,)
        _mish_prod_kernel[grid](x, out, B, C, H, W, num_warps=4)
        return out

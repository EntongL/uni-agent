import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, OUT, H, W, W_H, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // W
    c = pid % W

    # Load the H mish values for this (b, c): X[b, 0, :, c].
    offs = tl.arange(0, BLOCK_H)
    h_mask = offs < H
    ptrs = X + (b * W_H + c) + offs * H
    x = tl.load(ptrs, mask=h_mask, other=0.0)

    # Mish: x * tanh(softplus(x)).
    # softplus(x) = max(x, 0) + ln(1 + exp(-|x|)), computed stably.
    softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    # tanh(s) = (e - 1) / (e + 1) with e = exp(2s).
    e = tl.exp(2.0 * softplus)
    mish = x * (e - 1.0) / (e + 1.0)

    # Product over the H axis. tl.prod is unavailable in this triton build, so
    # reduce the log-abs magnitude with a sum and recover the exact sign from
    # the parity of the number of negative factors among the valid lanes.
    neg = tl.where(h_mask & (mish < 0.0), 1.0, 0.0)
    neg_count = tl.sum(neg, axis=0)
    sgn = tl.where((neg_count % 2.0) > 0.0, -1.0, 1.0)

    log_abs = tl.where(h_mask, tl.log(tl.abs(mish)), 0.0)
    log_sum = tl.sum(log_abs, axis=0)

    res = sgn * tl.exp(log_sum)
    tl.store(OUT + b * W + c, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, W), dtype=x.dtype, device=x.device)
        BLOCK_H = triton.next_power_of_2(H)
        _mish_prod_kernel[(B * C,)](x, out, H, W, W * H, BLOCK_H)
        return out

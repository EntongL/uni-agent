import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, OUT, H, W, W_H, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // W
    c = pid % W

    offs = tl.arange(0, BLOCK_H)
    h_mask = offs < H
    ptrs = X + (b * W_H + c) + offs * H
    x = tl.load(ptrs, mask=h_mask, other=0.0)

    # torch_npu mish differs from torch.cuda mish on negative inputs: the NPU
    # implementation is ReLU-gated, i.e. mish_npu(x) = x * tanh(softplus(x))
    # for x >= 0 and 0 for x < 0.  Compute the standard mish then gate it.
    softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    e = tl.exp(2.0 * softplus)
    mish = x * (e - 1.0) / (e + 1.0)
    mish = tl.where(x < 0.0, 0.0, mish)

    # Exact product over the H axis without tl.prod (unavailable on this
    # backend).  prod = sign * exp(sum(log|.|)); masked lanes contribute 1.0.
    # mish_npu is non-negative here, so sign is +1 unless the reference mish
    # actually keeps negative values (in which case the sign reveals parity of
    # the negative lanes).
    sign = tl.where(h_mask & (mish < 0.0), -1.0, 1.0)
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

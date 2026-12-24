import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rne(v):
    # round-to-nearest-even (matches torch Tensor.int() = c10::convert)
    f = tl.floor(v)
    frac = v - f
    r = tl.where(frac > 0.5, f + 1.0, f)
    r = tl.where((frac == 0.5) & ((f.to(tl.int32) & 1) == 1), f + 1.0, r)
    return r


@triton.jit
def _bn2d_kernel(
    x_ptr,          # [B, C, H, W] float32
    other_ptr,      # [B, C, H, W] float32
    weight_ptr,     # [C]
    bias_ptr,       # [C]
    out_ptr,        # [B, C, H, W] float32
    C,
    n_hw,           # H * W
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % C
    b = pid // C

    base = (b * C + c) * n_hw
    offs = tl.arange(0, BLOCK_SIZE)

    mean = tl.zeros((), dtype=tl.float32)
    var = tl.zeros((), dtype=tl.float32)

    for start in range(0, n_hw, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_hw
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        mean += tl.sum(x)
        var += tl.sum(x * x)

    mean = mean / n_hw
    # biased variance, matches torch batch_norm training mode
    var = var / n_hw - mean * mean

    w = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    inv_std = 1.0 / tl.sqrt(var + eps)

    for start in range(0, n_hw, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_hw
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        bn = (x - mean) * inv_std * w + bias
        o = tl.load(other_ptr + base + idx, mask=mask, other=0.0)
        bni = _rne(bn).to(tl.int32)
        oi = _rne(o).to(tl.int32)
        res = tl.where(mask, (bni ^ oi).to(tl.float32), 0.0)
        tl.store(out_ptr + base + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        n_hw = H * W
        BLOCK_SIZE = 1024
        grid = (B * C,)
        _bn2d_kernel[grid](
            x, self.other,
            self.batch_norm.weight, self.batch_norm.bias,
            out,
            C, n_hw, self.batch_norm.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

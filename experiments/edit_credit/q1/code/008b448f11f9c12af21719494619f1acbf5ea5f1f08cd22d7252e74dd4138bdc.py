import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                     n, hw, eps,
                     BLOCK_SIZE: tl.constexpr):
    # One program per channel. Each program reduces over its channel's
    # (N, H, W) elements to get the per-channel mean/var, then normalizes.
    c = tl.program_id(0)
    base = c * hw
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, hw, BLOCK_SIZE):
        idx = base + off + tl.arange(0, BLOCK_SIZE)
        mask = idx < base + hw
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += v
        acc2 += v * v
    s = tl.sum(acc, axis=0)
    s2 = tl.sum(acc2, axis=0)
    mean = s / hw
    # unbiased (Bessel) variance, matching nn.BatchNorm2d
    var = (s2 / hw - mean * mean) * (hw / (hw - 1.0))
    inv_std = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    for off in range(0, hw, BLOCK_SIZE):
        idx = base + off + tl.arange(0, BLOCK_SIZE)
        mask = idx < base + hw
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * inv_std * w + b
        tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        c = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        output = torch.empty_like(x)
        grid = (c,)
        _bn_fused_kernel[grid](x, self.bn.weight, self.bn.bias, output,
                               n, hw, self.bn.eps, BLOCK_SIZE=4096)
        return output

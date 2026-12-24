import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    X, Other, Out, scale, shift,
    C, HW, total_elems,
    BLOCK: tl.constexpr,
):
    # bn(x) = x * scale[ch] + shift[ch], then out = (int(bn) ^ int(other)).float()
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = total_elems // num_progs
    start = pid * stride
    end = start + stride
    if pid == num_progs - 1:
        end = total_elems
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        xv = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ov = tl.load(Other + idx, mask=mask, other=0.0)
        ch = (idx // HW) % C
        s = tl.load(scale + ch, mask=mask, other=1.0).to(tl.float32)
        sh = tl.load(shift + ch, mask=mask, other=0.0).to(tl.float32)
        yv = xv * s + sh
        yi = yv.to(tl.int32)
        oi = ov.to(tl.int32)
        xr = yi ^ oi
        tl.store(Out + idx, xr.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        hw = h * w
        total_elems = x.numel()
        other = self.other.contiguous()
        out = torch.empty_like(x)
        # Precompute scale and shift to match PyTorch batchnorm eval exactly
        # PyTorch: scale = weight / sqrt(running_var + eps), shift = bias - running_mean * scale
        rv = self.batch_norm.running_var.float()
        rm = self.batch_norm.running_mean.float()
        eps = self.batch_norm.eps
        scale = self.batch_norm.weight.float() / torch.sqrt(rv + eps)
        shift = self.batch_norm.bias.float() - rm * scale
        BLOCK = 1024
        grid = (256,)
        _bn_xor_kernel[grid](
            x, other, out, scale, shift,
            c, hw, total_elems,
            BLOCK=BLOCK,
        )
        return out

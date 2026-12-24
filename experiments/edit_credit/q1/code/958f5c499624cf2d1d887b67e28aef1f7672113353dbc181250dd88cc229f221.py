import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    X, Other, Out, weight, bias, running_mean, running_var,
    C, HW, total_elems, eps,
    BLOCK: tl.constexpr,
):
    # Match PyTorch batchnorm eval exactly:
    # inv_std = 1.0 / sqrt(rv + eps)
    # result = (x - rm) * inv_std * w + b
    # then out = (int(result) ^ int(other)).float()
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
        w = tl.load(weight + ch, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias + ch, mask=mask, other=0.0).to(tl.float32)
        rm = tl.load(running_mean + ch, mask=mask, other=0.0).to(tl.float32)
        rv = tl.load(running_var + ch, mask=mask, other=1.0).to(tl.float32)
        inv_std = 1.0 / tl.sqrt(rv + eps)
        yv = (xv - rm) * inv_std * w + b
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
        BLOCK = 1024
        grid = (256,)
        _bn_xor_kernel[grid](
            x, other, out,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            c, hw, total_elems, self.batch_norm.eps,
            BLOCK=BLOCK,
        )
        return out

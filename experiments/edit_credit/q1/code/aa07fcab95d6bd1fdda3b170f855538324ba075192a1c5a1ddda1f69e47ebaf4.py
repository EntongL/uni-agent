import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_relu_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch, num_features, eps,
    BLOCK: tl.constexpr,
):
    f = tl.program_id(0)
    if f >= num_features:
        return
    # Accumulate sum and sum-of-squares over the batch dimension.
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, batch, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        mask = rows < batch
        vals = tl.load(x_ptr + rows * num_features + f, mask=mask, other=0.0).to(tl.float32)
        total += vals
        total_sq += vals * vals
    mean = tl.sum(total) / batch
    var = tl.sum(total_sq) / batch - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # Second pass: normalize and write.
    for start in range(0, batch, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        mask = rows < batch
        vals = tl.load(x_ptr + rows * num_features + f, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        w = tl.load(weight_ptr + f).to(tl.float32)
        b = tl.load(bias_ptr + f).to(tl.float32)
        y = norm * w + b
        y = tl.maximum(y, 0.0)
        tl.store(out_ptr + rows * num_features + f, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        x = x.contiguous()
        batch, num_features = x.shape
        out = torch.empty_like(x)
        BLOCK = 128
        grid = (num_features,)
        _bn_relu_kernel[grid](
            x, self.weight, self.bias, out,
            batch, num_features, self.eps,
            BLOCK=BLOCK,
        )
        return out

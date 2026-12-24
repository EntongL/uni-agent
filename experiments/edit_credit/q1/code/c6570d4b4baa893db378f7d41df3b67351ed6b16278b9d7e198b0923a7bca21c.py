import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr, weight_ptr, bias_ptr, out_ptr,
    mean_ptr, var_ptr,
    N, C, HW, eps,
    BLOCK: tl.constexpr,
):
    # Element-wise: apply precomputed batchnorm + bitwise_xor
    # Grid: 256 programs, loop over elements
    pid = tl.program_id(0)
    total = N * C * HW

    for base in range(pid * BLOCK, total, 256 * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # linear index -> n, c, hw
        n = offs // (C * HW)
        c = (offs // HW) % C
        hw = offs % HW
        idx = offs  # linear index into x (NCHW contiguous)

        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        mean = tl.load(mean_ptr + c, mask=mask, other=0.0)
        var = tl.load(var_ptr + c, mask=mask, other=0.0)
        w = tl.load(weight_ptr + c, mask=mask, other=1.0)
        b = tl.load(bias_ptr + c, mask=mask, other=0.0)
        normed = (x - mean) / tl.sqrt(var + eps) * w + b
        other_val = tl.load(other_ptr + idx, mask=mask, other=0)
        result = ((normed.to(tl.int32) ^ other_val.to(tl.int32))).to(tl.float32)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.batch_norm.eps

        # Compute batchnorm statistics using PyTorch (exact match)
        # Train mode: use input batch statistics
        x_flat = x.view(N, C, HW)
        mean = x_flat.mean(dim=(0, 2))  # shape: (C,)
        var = x_flat.var(dim=(0, 2), unbiased=False)  # shape: (C,)

        out = torch.empty_like(x)
        _bn2d_xor_kernel[(256,)](
            x, self.other,
            self.batch_norm.weight, self.batch_norm.bias,
            out,
            mean, var,
            N, C, HW, eps,
            BLOCK=1024,
            num_warps=4,
        )
        return out

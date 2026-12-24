import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    x_ptr, other_ptr, weight_ptr, bias_ptr,
    mean_ptr, rstd_ptr,
    out_ptr,
    N, C, H, W,
    BLOCK: tl.constexpr,
):
    # Total number of elements
    total = N * C * H * W
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)

    # Stride over the flattened tensor using tl.num_programs(0)
    for off in range(pid * BLOCK, total, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x_val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        other_val = tl.load(other_ptr + idx, mask=mask, other=0.0)

        # Determine channel index for each element
        # Layout: (N, C, H, W) flattened -> index = ((n * C + c) * H + h) * W + w
        # channel = (idx // (H * W)) % C
        hw = H * W
        channel = (idx // hw) % C

        # Load per-channel params
        mean_c = tl.load(mean_ptr + channel, mask=mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + channel, mask=mask, other=0.0)
        w_c = tl.load(weight_ptr + channel, mask=mask, other=0.0)
        b_c = tl.load(bias_ptr + channel, mask=mask, other=0.0)

        # BatchNorm: y = (x - mean) * rstd * weight + bias
        y = (x_val - mean_c) * rstd_c * w_c + b_c
        y_int = y.to(tl.int32)
        other_int = other_val.to(tl.int32)
        result = (y_int ^ other_int).to(tl.float32)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x_4d = x
        mean = x_4d.mean(dim=(0, 2, 3))
        var = x_4d.var(dim=(0, 2, 3), unbiased=True)
        rstd = torch.rsqrt(var + self.batch_norm.eps)

        out = torch.empty_like(x)
        N, C, H, W = x.shape
        total = N * C * H * W
        BLOCK = 4096
        grid = (256,)

        _bn_xor_kernel[grid](
            x, self.other, self.batch_norm.weight, self.batch_norm.bias,
            mean, rstd,
            out, N, C, H, W,
            BLOCK=BLOCK,
        )
        return out

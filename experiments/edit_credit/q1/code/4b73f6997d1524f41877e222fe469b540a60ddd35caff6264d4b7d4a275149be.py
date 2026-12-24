import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr, running_mean_ptr, running_var_ptr, weight_ptr, bias_ptr,
    num_batches, num_features, spatial, eps,
    N, C, H, W,
    BLOCK: tl.constexpr,
):
    # x: [N, C, H, W], other: [N, C, H, W]
    # BatchNorm2d in eval mode: per-channel stats over N*H*W
    # out = ((x - rm) / sqrt(rvar + eps) * w + b).int() ^ other.int() -> float
    pid = tl.program_id(0)
    # Each program handles a chunk of the flattened N*C*HW tensor
    total = N * C * H * W
    # grid of 256 programs, loop tiles
    num_programs = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num_programs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # compute channel index c = offs // (H*W)
        c = offs // (H * W)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        rm = tl.load(running_mean_ptr + c, mask=mask, other=0.0)
        rv = tl.load(running_var_ptr + c, mask=mask, other=1.0)
        w = tl.load(weight_ptr + c, mask=mask, other=1.0)
        b = tl.load(bias_ptr + c, mask=mask, other=0.0)
        normed = (x - rm) / tl.sqrt(rv + eps) * w + b
        other_val = tl.load(other_ptr + offs, mask=mask, other=0)
        result = (tl.bitwise_xor(normed.to(tl.int32), other_val.to(tl.int32))).to(tl.float32)
        tl.store(x_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        self.batch_norm.eval()
        N, C, H, W = x.shape
        total = N * C * H * W
        BLOCK = 1024
        grid = (256,)
        _bn2d_xor_kernel[grid](
            x, self.other,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.batch_norm.weight, self.batch_norm.bias,
            N, C, H * W, self.batch_norm.eps,
            N, C, H, W,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return x

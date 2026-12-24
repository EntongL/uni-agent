import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_instancenorm_kernel(
    x_ptr, out_ptr,
    H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one (batch, channel) plane
    pid = tl.program_id(0)
    # x shape: (B, C, H, W)
    # pid maps to (b, c)
    C = tl.num_programs(0) // H  # not quite; we need to know C
    # Actually we pass C as a parameter
    pass


@triton.jit
def _selu_instancenorm_kernel_impl(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid = b * C + c
    b = pid // C
    c = pid % C
    base = (b * C + c) * H * W
    total = H * W

    # compute mean and variance over the spatial dims
    s = 0.0
    sq = 0.0
    for i in range(0, total, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        # apply SELU
        alpha = 1.6732632423543772
        scale = 1.0507009873554805
        selu_vals = tl.where(vals > 0, vals, alpha * (tl.exp(vals) - 1))
        s += tl.sum(selu_vals)
        sq += tl.sum(selu_vals * selu_vals)

    mean = s / total
    var = sq / total - mean * mean
    std = tl.sqrt(var + 1e-5)

    # write normalized output
    for i in range(0, total, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        alpha = 1.6732632423543772
        scale = 1.0507009873554805
        selu_vals = tl.where(vals > 0, vals, alpha * (tl.exp(vals) - 1))
        norm_vals = (selu_vals - mean) / std
        tl.store(out_ptr + base + offs, norm_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (B * C,)
        BLOCK_SIZE = 4096
        _selu_instancenorm_kernel_impl[grid](x, out, B, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out

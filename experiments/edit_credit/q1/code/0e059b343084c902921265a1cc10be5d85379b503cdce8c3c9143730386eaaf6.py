import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_instancenorm_kernel(
    x_ptr, out_ptr, plane_size, eps,
    BLOCK: tl.constexpr,
):
    # One program per (batch, channel) plane.
    plane_id = tl.program_id(0)
    base = plane_id * plane_size
    offs = tl.arange(0, BLOCK)
    alpha = 1.0507009873554804934193349852946
    scale = 1.0499330954944892137830327490261

    total = 0.0
    total_sq = 0.0
    for start in range(0, plane_size, BLOCK):
        idx = start + offs
        mask = idx < plane_size
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        y = tl.where(v > 0, v, alpha * tl.exp(v) - alpha)
        y = scale * y
        total += tl.sum(tl.where(mask, y, 0.0))
        total_sq += tl.sum(tl.where(mask, y * y, 0.0))

    mean = total / plane_size
    var = total_sq / plane_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    for start in range(0, plane_size, BLOCK):
        idx = start + offs
        mask = idx < plane_size
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        y = tl.where(v > 0, v, alpha * tl.exp(v) - alpha)
        y = scale * y
        out = (y - mean) * rstd
        tl.store(out_ptr + base + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super(ModelNew, self).__init__()
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, channels, height, width = x.shape
        plane_size = height * width
        n_planes = batch * channels
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (n_planes,)
        _selu_instancenorm_kernel[grid](
            x, out, plane_size, self.eps, BLOCK=BLOCK,
        )
        return out

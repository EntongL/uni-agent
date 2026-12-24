import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    alpha = 1.0507009873554804934193349852946
    scale = 1.0499330954944892137830327490261
    y = tl.where(x > 0, x, alpha * tl.exp(x) - alpha)
    y = scale * y
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _instancenorm_kernel(x_ptr, out_ptr, height, width, eps, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) plane of size height*width
    plane_id = tl.program_id(0)
    plane_size = height * width
    offs = tl.arange(0, BLOCK)
    # compute mean and var over the whole plane
    total = 0.0
    total_sq = 0.0
    for start in range(0, plane_size, BLOCK):
        idx = start + offs
        mask = idx < plane_size
        v = tl.load(x_ptr + plane_id * plane_size + idx, mask=mask, other=0.0)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    mean = total / plane_size
    var = total_sq / plane_size - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for start in range(0, plane_size, BLOCK):
        idx = start + offs
        mask = idx < plane_size
        v = tl.load(x_ptr + plane_id * plane_size + idx, mask=mask, other=0.0)
        y = (v - mean) * rstd
        tl.store(out_ptr + plane_id * plane_size + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super(ModelNew, self).__init__()
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        selu_out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SELU = 1024
        grid_selu = (triton.cdiv(n_elements, BLOCK_SELU),)
        _selu_kernel[grid_selu](x, selu_out, n_elements, BLOCK=BLOCK_SELU)

        shape = x.shape
        if len(shape) == 4:
            batch, channels, height, width = shape
        else:
            batch, channels = shape[0], shape[1]
            height, width = 1, shape[2]
        out = torch.empty_like(selu_out)
        grid_norm = (batch * channels,)
        BLOCK_NORM = 1024
        _instancenorm_kernel[grid_norm](
            selu_out, out, height, width, self.eps, BLOCK=BLOCK_NORM
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_reduce_kernel(
    x_ptr, selu_ptr, sum_ptr, sumsq_ptr,
    plane_size, total_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    alpha = 1.0507009873554804934193349852946
    scale = 1.0499330954944892137830327490261
    for tile in range(pid, total_elements, num_progs * BLOCK):
        idx = tile + offs
        mask = idx < total_elements
        v = tl.load(x_ptr + idx, mask=mask, other=0.0)
        y = tl.where(v > 0, v, alpha * tl.exp(v) - alpha)
        y = scale * y
        tl.store(selu_ptr + idx, y, mask=mask)
        plane = idx // plane_size
        tl.atomic_add(sum_ptr + plane, tl.sum(tl.where(mask, y, 0.0)))
        tl.atomic_add(sumsq_ptr + plane, tl.sum(tl.where(mask, y * y, 0.0)))


@triton.jit
def _apply_kernel(
    selu_ptr, out_ptr, sum_ptr, sumsq_ptr,
    plane_size, total_elements, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for tile in range(pid, total_elements, num_progs * BLOCK):
        idx = tile + offs
        mask = idx < total_elements
        y = tl.load(selu_ptr + idx, mask=mask, other=0.0)
        plane = idx // plane_size
        s = tl.load(sum_ptr + plane)
        sq = tl.load(sumsq_ptr + plane)
        mean = s / plane_size
        var = sq / plane_size - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        out = (y - mean) * rstd
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super(ModelNew, self).__init__()
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        batch, channels, height, width = shape
        plane_size = height * width
        n_planes = batch * channels
        total_elements = x.numel()

        selu_out = torch.empty_like(x)
        out = torch.empty_like(x)
        sum_buf = torch.zeros(n_planes, dtype=torch.float32, device=x.device)
        sumsq_buf = torch.zeros(n_planes, dtype=torch.float32, device=x.device)

        BLOCK = 1024
        grid = (256,)

        _selu_reduce_kernel[grid](
            x, selu_out, sum_buf, sumsq_buf,
            plane_size, total_elements,
            BLOCK=BLOCK,
        )
        _apply_kernel[grid](
            selu_out, out, sum_buf, sumsq_buf,
            plane_size, total_elements, self.eps,
            BLOCK=BLOCK,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # High-accuracy erf via the Zelen & Severo / Numerical Recipes rational form.
    # |err| < 1.5e-7 for all x.
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _relu_gelu_max_kernel(x_ptr, out_ptr, C, HN, total, BLOCK: tl.constexpr):
    # x layout: [M, C, ...] with trailing dims flattened to HN.
    # element (m, c, hn) at m*C*HN + c*HN + hn
    # out layout: [M, 1, ...] flattened to M*HN; element (m, hn) at m*HN + hn
    num_progs = tl.num_programs(0)
    for base in range(0, total, num_progs):
        idx = base + tl.program_id(0)
        if idx < total:
            m = idx // HN
            hn = idx % HN
            c_offsets = tl.arange(0, 8)
            vals = tl.load(x_ptr + (m * C + c_offsets) * HN + hn,
                           mask=c_offsets < C, other=0.0)
            vals = tl.maximum(vals, 0.0)
            vals = vals * 0.5 * (1.0 + _erf_approx(vals * 0.7071067811865476))
            result = tl.max(vals, axis=0)
            tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        M, C = shape[0], shape[1]
        HN = 1
        for s in shape[2:]:
            HN *= s
        out_shape = [M] + [1] * (len(shape) - 2) + list(shape[2:])
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        total = M * HN
        grid = (256,)
        _relu_gelu_max_kernel[grid](x, out, C, HN, total, BLOCK=8)
        return out

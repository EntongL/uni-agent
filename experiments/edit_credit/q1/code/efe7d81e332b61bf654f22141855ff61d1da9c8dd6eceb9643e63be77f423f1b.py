import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_scalar_kernel(x_ptr, out_ptr, n_elements,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # F.kl_div(input, target) with input = relu(x), target = x.
    # element = input * (log(input) - log(target))
    acc = 0.0
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        input_v = tl.maximum(x, 0.0)
        target_v = x
        input_safe = tl.where(input_v > 0, input_v, 1.0)
        target_safe = tl.where(target_v > 0, target_v, 1.0)
        kl = input_v * (tl.log(input_safe) - tl.log(target_safe))
        acc += tl.sum(kl, axis=0)
    # Reduce across the fixed grid of programs.
    tl.atomic_add(out_ptr, acc)


@triton.jit
def _bias_kernel(scalar_ptr, bias_ptr, out_ptr, n_cols,
                 BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n_cols
    scalar = tl.load(scalar_ptr)
    bias = tl.load(bias_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, scalar + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        n_cols = x.shape[-1]
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        scalar = torch.zeros(1, dtype=x.dtype, device=x.device)
        _kl_scalar_kernel[grid](x, scalar, n_elements, BLOCK=BLOCK)
        mean = scalar[0] / n_elements
        out = torch.empty(n_cols, dtype=x.dtype, device=x.device)
        _bias_kernel[(1,)](mean, self.bias, out, n_cols,
                           BLOCK=triton.next_power_of_2(n_cols))
        return out

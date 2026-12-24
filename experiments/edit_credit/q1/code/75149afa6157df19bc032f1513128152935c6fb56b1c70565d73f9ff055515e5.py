import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_sum_kernel(x_ptr, partial_ptr, n_elements,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # Each program loops over tiles so a fixed grid covers the whole tensor.
    acc = 0.0
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        target = tl.maximum(x, 0.0)
        input_safe = tl.where(x > 0, x, 1.0)
        target_safe = tl.where(target > 0, target, 1.0)
        kl = x * (tl.log(input_safe) - tl.log(target_safe))
        acc += tl.sum(kl, axis=0)
    tl.store(partial_ptr + pid, acc)


@triton.jit
def _bias_kernel(mean_ptr, bias_ptr, out_ptr, n_cols,
                 BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n_cols
    mean = tl.load(mean_ptr)
    bias = tl.load(bias_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, mean + bias, mask=mask)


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
        partial = torch.empty(256, dtype=x.dtype, device=x.device)
        _kl_div_sum_kernel[grid](x, partial, n_elements, BLOCK=BLOCK)
        mean = partial.sum() / n_elements
        out = torch.empty(n_cols, dtype=x.dtype, device=x.device)
        _bias_kernel[(1,)](mean, self.bias, out, n_cols,
                           BLOCK=triton.next_power_of_2(n_cols))
        return out

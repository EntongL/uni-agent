import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_mean_kernel(
    x_ptr,
    mean_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    # Single program reduces the whole tensor to the mean of
    # F.kl_div(input=x, target=relu(x), reduction='none') = r * (log(r) - x).
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        # Guard log against 0 (log(0) -> NaN on the NPU backend); the
        # r * (...) product is 0 there regardless.
        log_r = tl.where(r > 0.0, tl.log(r), 0.0)
        acc += r * (log_r - x)
    tl.store(mean_ptr, tl.sum(acc) / n_elements)


@triton.jit
def _add_mean_bias_kernel(
    mean_ptr,
    bias_ptr,
    out_ptr,
    n_bias,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_bias
    mean = tl.load(mean_ptr)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, mean + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        n_bias = self.bias.numel()
        dev = x.device

        mean = torch.empty(1, dtype=torch.float32, device=dev)
        _kl_mean_kernel[(1,)](x, mean, n_elements, BLOCK=1024, num_warps=4)

        out = torch.empty(n_bias, dtype=torch.float32, device=dev)
        _add_mean_bias_kernel[(1,)](mean, self.bias, out, n_bias,
                                    BLOCK=1024, num_warps=1)
        return out

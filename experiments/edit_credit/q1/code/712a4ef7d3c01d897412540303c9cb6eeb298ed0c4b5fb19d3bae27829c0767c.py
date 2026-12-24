import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_partial_sum_kernel(
    x_ptr,
    part_ptr,
    n_blocks,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid, n_blocks, npg):
        offs = start * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs).to(tl.float32)
        r = tl.maximum(x, 0.0)
        # F.kl_div(input=x, target=r, reduction='none') = r * (log(r) - x)
        # Guard log against 0 (log(0) -> NaN on the NPU backend); the
        # r * (...) product is 0 there regardless.
        log_r = tl.where(r > 0.0, tl.log(r), 0.0)
        acc += r * (log_r - x)

    tl.store(part_ptr + pid, tl.sum(acc))


@triton.jit
def _kl_reduce_kernel(
    part_ptr,
    mean_ptr,
    n_parts,
    total_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_parts
    vals = tl.load(part_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    tl.store(mean_ptr, s / total_elements)


@triton.jit
def _add_bias_kernel(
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
        BLOCK = 1024
        n_blocks = (n_elements + BLOCK - 1) // BLOCK
        dev = x.device

        partial = torch.empty(256, dtype=torch.float32, device=dev)
        _kl_partial_sum_kernel[(256,)](
            x, partial, n_blocks, BLOCK=BLOCK, num_warps=4
        )

        mean = torch.empty(1, dtype=torch.float32, device=dev)
        _kl_reduce_kernel[(1,)](
            partial, mean, 256, n_elements, BLOCK=256, num_warps=1
        )

        out = torch.empty(n_bias, dtype=torch.float32, device=dev)
        _add_bias_kernel[(1,)](
            mean, self.bias, out, n_bias, BLOCK=1024, num_warps=1
        )
        return out

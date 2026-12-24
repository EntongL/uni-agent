import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_sum_kernel(
    x_ptr,
    part_ptr,
    n_blocks,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    local = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid, n_blocks, npg):
        offs = start * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs).to(tl.float32)
        r = tl.maximum(x, 0.0)
        # F.kl_div(input=x, target=r, reduction='none') = r * (log(r) - x)
        # Guard log against 0 (log(0) -> NaN on the NPU backend); the
        # r * (...) product is 0 there regardless.
        log_r = tl.where(r > 0.0, tl.log(r), 0.0)
        local += r * (log_r - x)

    tl.store(part_ptr + pid, tl.sum(local))


@triton.jit
def _kl_mean_bias_elementwise_kernel(
    x_ptr,
    bias_ptr,
    part_ptr,
    out_ptr,
    n_blocks,
    n_parts,
    n_elements,
    in_features,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    # reduce the 256 partial sums to the global mean
    pacc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_parts, npg):
        poffs = start + tl.arange(0, BLOCK)
        pmask = poffs < n_parts
        pacc += tl.load(part_ptr + poffs, mask=pmask, other=0.0)
    mean = tl.sum(pacc) / n_elements

    # elementwise output over the full tensor: term + mean + bias
    for start in range(pid, n_blocks, npg):
        offs = start * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs).to(tl.float32)
        r = tl.maximum(x, 0.0)
        log_r = tl.where(r > 0.0, tl.log(r), 0.0)
        term = r * (log_r - x)
        b = tl.load(bias_ptr + (offs % in_features)).to(tl.float32)
        tl.store(out_ptr + offs, term + mean + b)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        BLOCK = 1024
        n_blocks = (n_elements + BLOCK - 1) // BLOCK
        dev = x.device

        out = torch.empty_like(x, dtype=torch.float32)
        partial = torch.empty(256, dtype=torch.float32, device=dev)

        _kl_sum_kernel[(256,)](
            x, partial, n_blocks, BLOCK=BLOCK, num_warps=4
        )
        _kl_mean_bias_elementwise_kernel[(256,)](
            x, self.bias, partial, out,
            n_blocks, 256, n_elements, self.in_features,
            BLOCK=BLOCK, num_warps=4,
        )
        return out

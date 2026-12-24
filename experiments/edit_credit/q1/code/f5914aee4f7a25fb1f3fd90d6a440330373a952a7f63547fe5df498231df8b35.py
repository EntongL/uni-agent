import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_term_kernel(
    x_ptr,
    term_ptr,
    n_blocks,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for start in range(pid, n_blocks, npg):
        offs = start * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs).to(tl.float32)
        r = tl.maximum(x, 0.0)
        # F.kl_div(input=x, target=r, reduction='none') = r * (log(r) - x)
        # Guard log against 0 (log(0) -> NaN on the NPU backend); the
        # r * (...) product is 0 there regardless.
        log_r = tl.where(r > 0.0, tl.log(r), 0.0)
        tl.store(term_ptr + offs, r * (log_r - x))


@triton.jit
def _kl_reduce_kernel(
    term_ptr,
    mean_ptr,
    n_blocks,
    total_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid, n_blocks, npg):
        offs = start * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(term_ptr + offs)

    tl.store(mean_ptr + pid, tl.sum(acc))


@triton.jit
def _kl_scalar_bias_kernel(
    mean_ptr,
    bias_ptr,
    out_ptr,
    n_parts,
    n_bias,
    total_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_parts
    parts = tl.load(mean_ptr + offs, mask=mask, other=0.0)
    mean = tl.sum(parts) / total_elements

    b = tl.load(bias_ptr + offs, mask=offs < n_bias, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, mean + b, mask=offs < n_bias)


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

        term = torch.empty(n_elements, dtype=torch.float32, device=dev)
        _kl_term_kernel[(256,)](
            x, term, n_blocks, BLOCK=BLOCK, num_warps=4
        )

        partial = torch.empty(256, dtype=torch.float32, device=dev)
        _kl_reduce_kernel[(256,)](
            term, partial, n_blocks, n_elements, BLOCK=BLOCK, num_warps=4
        )

        out = torch.empty(n_bias, dtype=torch.float32, device=dev)
        _kl_scalar_bias_kernel[(1,)](
            partial, self.bias, out, 256, n_bias, n_elements,
            BLOCK=1024, num_warps=1
        )
        return out

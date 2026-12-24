import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_relu_term_kernel(
    x_ptr,
    term_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    # Compute the per-element F.kl_div(input=x, target=relu(x)) value.
    # F.kl_div(input, target) = target * log(target / input) - target + input
    #                        = target * (log(target) - log(input))
    # With target = relu(x) >= 0. When target == 0 the term is 0 (0 * log(0) -> 0).
    # We guard log(target) with where() so log(0) never produces a NaN on the
    # NPU backend; the product is 0 there regardless.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)  # relu(x)
        log_r = tl.where(r > 0.0, tl.log(r), 0.0)
        val = r * (log_r - x)
        val = tl.where(mask, val, 0.0)
        tl.store(term_ptr + offs, val, mask=mask)


@triton.jit
def _kl_mean_kernel(
    term_ptr,
    bias_ptr,
    out_ptr,
    n_elements,
    n_bias,
    BLOCK: tl.constexpr,
):
    # Reduce the per-element kl terms to their mean (reduction="mean"),
    # then add the per-column bias to produce the final (in_features,) output.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(pid * BLOCK, n_elements, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        acc += tl.load(term_ptr + offs, mask=mask, other=0.0)
    part = tl.sum(acc)
    tl.store(out_ptr + pid, part)


@triton.jit
def _kl_scalar_bias_kernel(
    partial_ptr,
    bias_ptr,
    out_ptr,
    n_parts,
    n_bias,
    n_elements,
    BLOCK: tl.constexpr,
):
    # Final scalar mean + per-column bias.
    offs = tl.arange(0, BLOCK)
    pmask = offs < n_parts
    parts = tl.load(partial_ptr + offs, mask=pmask, other=0.0)
    mean = tl.sum(parts) / n_elements

    bmask = offs < n_bias
    b = tl.load(bias_ptr + offs, mask=bmask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, mean + b, mask=bmask)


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
        BLOCK = 1024

        term = torch.empty(n_elements, dtype=torch.float32, device=dev)
        _kl_relu_term_kernel[(256,)](
            x, term, n_elements, BLOCK=BLOCK, num_warps=4
        )

        partial = torch.empty(256, dtype=torch.float32, device=dev)
        _kl_mean_kernel[(256,)](
            term, self.bias, partial, n_elements, n_bias, BLOCK=BLOCK, num_warps=4
        )

        out = torch.empty(n_bias, dtype=torch.float32, device=dev)
        _kl_scalar_bias_kernel[(1,)](
            partial, self.bias, out, 256, n_bias, n_elements,
            BLOCK=1024, num_warps=1
        )
        return out

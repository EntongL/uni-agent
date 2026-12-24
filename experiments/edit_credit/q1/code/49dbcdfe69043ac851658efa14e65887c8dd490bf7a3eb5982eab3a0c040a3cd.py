import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_bce_kernel(logits_ptr, targets_ptr, x_ptr, loss_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    t = tl.load(targets_ptr + offs, mask=mask, other=0.0)

    # GELU using erf - use tl.erf if available, else approximate
    sqrt_half: tl.constexpr = 0.70710678118654752440084436210485
    arg = x * sqrt_half
    # Use a high-precision rational approximation for erf
    # |erf(x) - p(x)| <= 1.2e-7 for |x| <= 5
    # Using the approximation from Numerical Recipes / Abramowitz & Stegun
    # erf(x) ~= 1 - ((a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2))
    # where t = 1/(1 + 0.3275911*x)
    # This has max error ~1.5e-7
    ax = tl.abs(arg)
    t_val = 1.0 / (1.0 + 0.3275911 * ax)
    t2 = t_val * t_val
    t3 = t2 * t_val
    t4 = t2 * t2
    t5 = t4 * t_val
    poly = t_val * (1.061405429 + t_val * (-1.453152027 + t_val * (1.421413741 + t_val * (-0.284496336 + t_val * 0.254829592))))
    erf_val = 1.0 - poly * tl.exp(-arg * arg)
    erf_val = tl.where(x >= 0, erf_val, -erf_val)
    gelu = 0.5 * x * (1.0 + erf_val)

    # BCEWithLogitsLoss applied to gelu output
    abs_gelu = tl.abs(gelu)
    bce = tl.maximum(gelu, 0.0) - gelu * t + tl.log(1.0 + tl.exp(-abs_gelu))

    tl.store(x_ptr + offs, gelu, mask=mask)
    tl.store(loss_ptr + offs, bce, mask=mask)


@triton.jit
def _reduce_kernel(loss_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(loss_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        x = torch.empty_like(logits)
        loss_elem = torch.empty_like(logits)
        loss_out = torch.empty((), device=logits.device, dtype=logits.dtype)
        n_elements = logits.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_bce_kernel[grid](logits, targets, x, loss_elem, n_elements, BLOCK=BLOCK)
        _reduce_kernel[grid](loss_elem, loss_out, n_elements, BLOCK=BLOCK)
        return loss_out / n_elements, x

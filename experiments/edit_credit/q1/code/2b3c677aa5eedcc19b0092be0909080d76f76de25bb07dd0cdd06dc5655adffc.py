import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * tl.sigmoid(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _kl_div_loss_kernel(x_ptr, target_ptr, out_ptr, n_elements, batch_size, BLOCK: tl.constexpr):
    # x is the SiLU-activated tensor, target is a probability distribution
    # KLDivLoss with reduction="batchmean": sum over all elements / batch_size
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    # element-wise: t * (log(t) - x)
    # guard log(0) with where
    safe_t = tl.where(t > 0, t, 1.0)
    term = t * (tl.log(safe_t) - x)
    total = tl.sum(term, axis=0)
    # accumulate across programs using atomics
    tl.atomic_add(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        batch_size, num_classes = x.shape
        n_elements = batch_size * num_classes

        silu_out = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _silu_kernel[grid](x, silu_out, n_elements, BLOCK=BLOCK)

        loss = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK2 = 1024
        grid2 = (triton.cdiv(n_elements, BLOCK2),)
        _kl_div_loss_kernel[grid2](silu_out, target, loss, n_elements, batch_size, BLOCK=BLOCK2)

        result = loss / batch_size
        return result

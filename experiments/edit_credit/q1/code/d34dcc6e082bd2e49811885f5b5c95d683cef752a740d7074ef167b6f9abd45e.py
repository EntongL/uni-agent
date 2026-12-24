import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kldiv_kernel(x_ptr, target_ptr, out_ptr, n_elements, batch_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    # SiLU: x * sigmoid(x)
    silu_x = x * tl.sigmoid(x)
    # KLDivLoss element-wise: t * (log(t) - silu_x)
    safe_t = tl.where(t > 0, t, 1.0)
    term = t * (tl.log(safe_t) - silu_x)
    total = tl.sum(term, axis=0)
    tl.atomic_add(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        batch_size, num_classes = x.shape
        n_elements = batch_size * num_classes

        loss = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _silu_kldiv_kernel[grid](x, target, loss, n_elements, batch_size, BLOCK=BLOCK)

        result = loss / batch_size
        return result

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kldiv_kernel(x_ptr, target_ptr, out_ptr, num_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elements
    x = tl.load(x_ptr + offs, mask=mask)
    target = tl.load(target_ptr + offs, mask=mask)
    sig = tl.sigmoid(x)
    # KLDivLoss default: log_target * target - target * log_input, reduction mean
    kl = target * tl.log(target) - target * tl.log(sig)
    tl.store(out_ptr + offs, kl, mask=mask)


@triton.jit
def _mean_kernel(inp_ptr, out_ptr, num_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elements
    vals = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    tl.store(out_ptr, total / num_elements)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        num_elements = x.numel()
        kl = torch.empty_like(x)
        out = torch.empty((), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(num_elements, BLOCK),)
        _kldiv_kernel[grid](x, target, kl, num_elements, BLOCK=BLOCK)
        _mean_kernel[(1,)](kl, out, num_elements, BLOCK=BLOCK)
        return out


def get_inputs():
    batch_size, classes = 64, 10
    x = torch.randn(batch_size, classes)
    target = torch.randn(batch_size, classes).softmax(dim=1)
    return [x, target]


def get_init_inputs():
    return []

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kldiv_mean_kernel(x_ptr, target_ptr, out_ptr, num_elements, BLOCK: tl.constexpr):
    # Single kernel launch: compute KLDivLoss (reduction='mean') and store the
    # final scalar directly. F.kl_div(input, target, reduction='mean') treats the
    # input as the log-probability, so per-element it is:
    #   target * (log(target) - input),  where input = sigmoid(x).
    # mean = sum / num_elements.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elements
    x = tl.load(x_ptr + offs, mask=mask)
    target = tl.load(target_ptr + offs, mask=mask)
    sig = tl.sigmoid(x)
    kl = target * (tl.log(target) - sig)
    local_sum = tl.sum(tl.where(mask, kl, 0.0))
    total = tl.atomic_add(out_ptr, local_sum) + local_sum
    # Only one program writes the final mean to the output slot.
    if pid == 0:
        tl.store(out_ptr + 1, total / num_elements)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        num_elements = x.numel()
        # out[0] is the atomic accumulator, out[1] holds the final mean scalar.
        out = torch.zeros(2, dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(num_elements, BLOCK),)
        _kldiv_mean_kernel[grid](x, target, out, num_elements, BLOCK=BLOCK)
        return out[1]


def get_inputs():
    batch_size, classes = 64, 10
    x = torch.randn(batch_size, classes)
    target = torch.randn(batch_size, classes).softmax(dim=1)
    return [x, target]


def get_init_inputs():
    return []

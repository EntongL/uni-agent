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
    # out_ptr[0] is the atomic sum accumulator; out_ptr[1] holds the final mean.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elements
    x = tl.load(x_ptr + offs, mask=mask)
    target = tl.load(target_ptr + offs, mask=mask)
    sig = tl.sigmoid(x)
    kl = target * (tl.log(target) - sig)
    local_sum = tl.sum(tl.where(mask, kl, 0.0))
    # atomic_add returns the value of the accumulator *before* this program's
    # contribution, so prev + local_sum is the running total after this program.
    prev = tl.atomic_add(out_ptr, local_sum)
    running = prev + local_sum
    # The program whose contribution is the last one to land sees the accumulator
    # still equal to `running` when it re-reads it (no later add has happened).
    # Only that program publishes the final mean, so there is exactly one writer.
    if tl.load(out_ptr) == running:
        tl.store(out_ptr + 1, running / num_elements)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        num_elements = x.numel()
        # out[0] = atomic sum accumulator, out[1] = final mean scalar.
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

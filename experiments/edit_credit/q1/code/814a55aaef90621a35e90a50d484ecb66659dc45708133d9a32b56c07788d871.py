import torch
import triton
import triton.language as tl


@triton.jit
def _log_softmax_argmax_kernel(X, OUT,
                               NUM_CLASSES,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NUM_CLASSES
    base = X + row * NUM_CLASSES
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, 0)
    shifted = x - x_max
    exp_shifted = tl.exp(shifted)
    sum_exp = tl.sum(exp_shifted, 0)
    log_softmax_val = shifted - tl.log(sum_exp)
    mx = tl.max(log_softmax_val, 0)
    eq = (log_softmax_val == mx) & mask
    first_idx = tl.min(tl.where(eq, offs, BLOCK_SIZE), 0)
    tl.store(OUT + row, first_idx.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C = x.shape
        out = torch.empty((B,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(C)
        _log_softmax_argmax_kernel[(B,)](x, out, C, BLOCK_SIZE=BLOCK_SIZE)
        return out

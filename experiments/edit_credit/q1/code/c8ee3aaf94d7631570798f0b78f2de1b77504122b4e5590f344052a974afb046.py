import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pow2(x):
    # next power of two >= x, via bit-twiddling (no loop)
    x = int(x) - 1
    x |= x >> 1
    x |= x >> 2
    x |= x >> 4
    x |= x >> 8
    x |= x >> 16
    x |= x >> 32
    return x + 1


@triton.jit
def _mse_reduction_kernel(PRED_PTR, TGT_PTR, OUT_PTR,
                          BLOCK_SIZE: tl.constexpr):
    """MSELoss(mean) then logical_not, as a 0-dim bool tensor.

    Each program reduces one contiguous BLOCK_SIZE block of the flattened
    (pred - tgt)^2 tensor and stores its partial sum at OUT[pid]. The program
    with pid 0 combines the partial sums (looping with tl.num_programs(0)) to
    the scalar mean and writes logical_not(mean) to OUT[0].

    logical_not of a non-negative float is True iff the value is exactly 0.0,
    so we emit (mean <= 0.0).
    """
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(PRED_PTR + offs)
    b = tl.load(TGT_PTR + offs)
    d = a - b
    partial = tl.sum(d * d)
    tl.store(OUT_PTR + pid, partial)
    if pid == 0:
        total_sum = partial
        for i in range(1, total):
            total_sum += tl.load(OUT_PTR + i)
        loss = total_sum / (total * BLOCK_SIZE)
        res = loss <= 0.0
        tl.store(OUT_PTR, res.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        # MSELoss (default reduction="mean") returns a 0-dim tensor; logical_not
        # of that scalar is also a 0-dim bool tensor. Replicate it in Triton.
        n_elem = torch.numel(predictions)
        if n_elem == 0:
            return torch.tensor(True, dtype=torch.bool, device=predictions.device)

        p = predictions.reshape(-1)
        t = targets.reshape(-1)
        BLOCK_SIZE = _pow2(4096)
        NUM_PROGS = _pow2((n_elem + BLOCK_SIZE - 1) // BLOCK_SIZE)
        out = torch.empty(NUM_PROGS, dtype=torch.int8, device=predictions.device)

        _mse_reduction_kernel[(NUM_PROGS,)](p, t, out, BLOCK_SIZE=BLOCK_SIZE)
        return out[0].bool()

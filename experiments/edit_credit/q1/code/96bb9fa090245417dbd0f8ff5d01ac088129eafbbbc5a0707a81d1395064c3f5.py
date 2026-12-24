import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_reduction_kernel(PRED_PTR, TGT_PTR, OUT_PTR,
                          BLOCK_SIZE: tl.constexpr):
    """Compute MSELoss = mean((pred - tgt)^2) over all elements, then store
    logical_not(loss) as a single bool (0-dim tensor).

    Each program reduces one contiguous block of the flattened tensor; the
    program with pid 0 combines all partial sums and writes the scalar result.
    """
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    a = tl.load(PRED_PTR + offs)
    b = tl.load(TGT_PTR + offs)
    d = a - b
    partial = tl.sum(d * d)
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
        out_shape = predictions.shape
        out_ndim = len(out_shape)
        if out_ndim == 0:
            n_elem = 1
            shape = ()
        else:
            n_elem = 1
            for s in out_shape:
                n_elem *= int(s)
            shape = tuple(int(s) for s in out_shape)

        p = predictions.reshape(-1)
        t = targets.reshape(-1)
        BLOCK_SIZE = 4096
        NUM_PROGS = (n_elem + BLOCK_SIZE - 1) // BLOCK_SIZE
        out = torch.empty(NUM_PROGS, dtype=torch.int8, device=predictions.device)

        _mse_reduction_kernel[(NUM_PROGS,)](p, t, out, BLOCK_SIZE)
        res = out[0].bool()
        if out_ndim == 0:
            return res
        return res.reshape(shape)


def get_inputs():
    predictions = torch.randn(32, 16, 32, 32)
    targets = torch.randn(32, 16, 32, 32)
    return [predictions, targets]


def get_init_inputs():
    return []

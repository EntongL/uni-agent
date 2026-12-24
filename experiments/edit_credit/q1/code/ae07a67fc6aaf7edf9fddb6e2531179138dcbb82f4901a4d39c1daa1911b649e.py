import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_clamp_kernel(X, Y, N_OUT, RED, BLOCK_R: tl.constexpr):
    # Mean over the last (contiguous) dim == self.input_size, then clamp to [0, 1].
    # X: (N_OUT, RED) contiguous. Y: (N_OUT,).
    # One program per output row: load the RED values of the row, reduce, clamp, store.
    r = tl.arange(0, BLOCK_R)
    for base in range(0, N_OUT, tl.num_programs(0)):
        offs = base * RED + r
        mask = r < RED
        vals = tl.load(X + offs, mask=mask, other=0.0)
        res = tl.sum(vals, axis=0) / RED
        res = tl.minimum(tl.maximum(res, 0.0), 1.0)
        tl.store(Y + base, res)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        red = shape[self.input_size]
        out_shape = shape[:self.input_size] + shape[self.input_size + 1:]
        n_out = 1
        for s in out_shape:
            n_out *= s
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        BLOCK_R = triton.next_power_of_2(max(1, red))
        grid = (256,)
        _mean_clamp_kernel[grid](x, out, n_out, red, BLOCK_R=BLOCK_R)
        return out

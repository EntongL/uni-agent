import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(x_ptr, out_ptr, threshold, height, width, TILE: tl.constexpr):
    total = height * width
    num_progs = tl.num_programs(0)
    prog = tl.program_id(0)
    for base in range(prog * TILE, total, num_progs * TILE):
        offs = base + tl.arange(0, TILE)
        mask = offs < total
        h = offs // width
        w = offs % width
        d = tl.arange(0, 4)
        dm = d < 3
        idx = d[:, None] * height * width + h[None, :] * width + w[None, :]
        vals = tl.load(x_ptr + idx, mask=dm[:, None] & mask[None, :], other=0.0)
        cond = vals > threshold
        all_true = tl.min(tl.where(dm[:, None], cond, 1), axis=0).to(tl.int32)
        best_val = tl.max(cond, axis=0)
        first_idx = tl.min(tl.where(cond == best_val[None, :], d[:, None], 4), axis=0)
        result = tl.where(all_true == 1, first_idx, 0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((height, width), device=x.device, dtype=torch.int32)
        _all_argmax_kernel[(256,)](
            x, out, self.threshold_value, height, width, TILE=128
        )
        return out

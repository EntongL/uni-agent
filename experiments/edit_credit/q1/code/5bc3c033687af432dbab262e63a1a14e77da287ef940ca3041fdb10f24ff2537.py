import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(X, Out, HW, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * HW
    best_val = tl.full([1], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([1], dtype=tl.int32)
    for start in range(0, HW, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < HW
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        # uniform scalar candidates via reduce
        m = tl.max(vals, axis=0)
        eq = (vals == m) & (vals > float('-inf'))
        cand_idx = tl.min(tl.where(eq, offs, HW), axis=0)
        take = m > best_val
        best_val = tl.where(take, m, best_val)
        best_idx = tl.where(take, cand_idx, best_idx)
    idx = best_idx.to(tl.float32)
    e2 = tl.exp(2.0 * idx)
    result = (e2 - 1.0) / (e2 + 1.0)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        hw = shape[-2] * shape[-1]
        batch = shape[0]
        out = torch.empty((batch,), dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = (batch,)
        _argmax_tanh_kernel[grid](x, out, hw, BLOCK=BLOCK)
        return out.reshape(shape[0], 1, 1, 1)

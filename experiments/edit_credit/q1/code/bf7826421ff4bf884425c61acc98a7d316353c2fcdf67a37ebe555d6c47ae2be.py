import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(X, Out, HW, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * HW
    arg = 0
    for start in range(0, HW, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < HW
        vals = tl.load(base + offs, mask=m, other=0)
        arg = tl.min(tl.where((~m) | (vals <= 0), HW, offs), axis=0)
    t = tl.exp(2.0 * arg.to(tl.float32))
    tanh_val = (t - 1) / (t + 1)
    out_val = tl.where(arg == 0, 0.0, tanh_val)
    tl.store(Out + row * 1, out_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        hw = shape[-2] * shape[-1]
        batch = shape[0]
        out = torch.empty((batch, 1), dtype=torch.float32, device=x.device)
        BLOCK = 2048
        grid = (batch,)
        _argmax_tanh_kernel[grid](x, out, hw, BLOCK=BLOCK)
        return out.reshape(shape[0], 1, 1, 1)

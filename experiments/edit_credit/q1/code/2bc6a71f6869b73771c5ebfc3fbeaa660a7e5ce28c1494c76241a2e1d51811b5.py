import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_softplus_sum_kernel(
    x_ptr, out_ptr,
    NUMEL,
    BLOCK: tl.constexpr,
):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, NUMEL, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < NUMEL
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        sp = tl.log(1.0 + tl.exp(v))
        mish = v * tl.math.tanh(sp)
        acc += tl.log(1.0 + tl.exp(mish))
    tl.store(out_ptr, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, hidden_features)
        self.mish = nn.Mish()
        self.softplus = nn.Softplus()

    def forward(self, x):
        lin = self.linear(x)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        grid = (1,)
        _mish_softplus_sum_kernel[grid](
            lin, out, lin.numel(),
            BLOCK=480,
            num_warps=4,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_max_kernel(X, Out, C, HW, N_ELTS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    # each output element corresponds to one (b, hw) position; reduce over C
    # total output elements = N_ELTS
    for idx in range(pid, N_ELTS, npg):
        b = idx // HW
        hw = idx % HW
        base = X + b * C * HW
        acc = float("-inf")
        for c in range(C):
            x = tl.load(base + c * HW + hw)
            v = tl.math.log2(x)
            acc = tl.maximum(acc, v)
        tl.store(Out + idx, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        channels = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        hw = height * width
        out = torch.empty((batch, height, width), device=x.device, dtype=x.dtype)
        n_elts = batch * hw
        _log2_max_kernel[(256,)](
            x, out, channels, hw, n_elts, BLOCK=1,
        )
        return out

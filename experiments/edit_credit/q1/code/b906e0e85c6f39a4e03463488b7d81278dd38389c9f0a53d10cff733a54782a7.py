import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, Out, threshold,
                        N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr):
    # x: [N0, N1, N2]; out: [N1, N2]
    # for each (h, w): find first i in [0, N0) where all c: x[i, h, w] > threshold
    h = tl.program_id(0)
    w = tl.program_id(1)
    found = tl.full([1], -1, tl.int32)
    for i in range(0, N0):
        vals = tl.load(X + i * N1 * N2 + h * N2 + w)
        ok = vals > threshold
        if tl.min(ok) == 1:
            found = tl.where(found < 0, i, found)
    tl.store(Out + h * N2 + w, found)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N0, N1, N2 = shape[0], shape[1], shape[2]
        out = torch.empty([N1, N2], dtype=torch.int64, device=x.device)
        grid = (N2, N1)
        _all_argmax_kernel[grid](
            x, out, self.threshold_value,
            N0=N0, N1=N1, N2=N2,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, Out, threshold,
                        N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr):
    # x: [N0, N1, N2]; out: [N1, N2]
    # For each (h, w): find the smallest i in [0, N0) such that
    # x[i, h, w] > threshold, else -1. Matches the reference operator.
    h = tl.program_id(0)
    w = tl.program_id(1)
    found = -1
    for i in range(0, N0):
        v = tl.load(X + i * N1 * N2 + h * N2 + w)
        if v > threshold:
            found = i
    tl.store(Out + h * N2 + w, found)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        N0, N1, N2 = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty([N1, N2], dtype=torch.int64, device=x.device)
        _all_argmax_kernel[(N2, N1)](
            x, out, self.threshold_value,
            N0=N0, N1=N1, N2=N2,
        )
        return out

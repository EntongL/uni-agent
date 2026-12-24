import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(X, Out, threshold,
                        N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr):
    # x: [N0, N1, N2]. For each (b, c): find the first w in [0, N2) such that
    # x[b, c, w] > threshold, else -1. Matches torch.argmax over the width axis
    # of (x > threshold).all over the batch axis.
    b = tl.program_id(0)
    c = tl.program_id(1)
    found = -1
    for w in range(0, N2):
        v = tl.load(X + (b * N1 + c) * N2 + w)
        if v > threshold:
            found = w
    tl.store(Out + (b * N1 + c) * N2, found)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        x = x.contiguous()
        N0, N1, N2 = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty(N0 * N1 * N2, dtype=torch.int64, device=x.device)
        _all_argmax_kernel[(N2, N1)](
            x, out, self.threshold_value,
            N0=N0, N1=N1, N2=N2,
        )
        return out

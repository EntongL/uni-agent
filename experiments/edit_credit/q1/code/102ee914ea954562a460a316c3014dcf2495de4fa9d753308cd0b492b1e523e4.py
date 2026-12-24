import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_threshold_kernel(T, O, THRESHOLD, M, C, D, E,
                                B: tl.constexpr):
    m = tl.program_id(0)
    idx = tl.arange(0, B)
    i = idx // (D * E)
    k = idx % (D * E)
    j = k // E
    e = k % E
    sj = C - 1 - j
    src = ((m * C + i) * D + sj) * E + e
    dst = ((m * C + i) * D + j) * E + e
    all_ok = tl.full((B,), True, tl.int1)
    vals = tl.load(T + src, mask=all_ok, other=0.0)
    tl.store(O + dst, vals > THRESHOLD, mask=all_ok)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        M, C, D, E = t.shape
        out = torch.empty((M, C, D, E), dtype=torch.bool, device=t.device)
        B = C * D * E
        _transpose_threshold_kernel[(M,)](
            t, out, threshold, M, C, D, E, B=B,
        )
        return out

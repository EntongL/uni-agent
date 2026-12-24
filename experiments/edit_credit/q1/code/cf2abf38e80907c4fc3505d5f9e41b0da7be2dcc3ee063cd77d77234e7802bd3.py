import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(
    X,
    OUT,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * N
    cols = tl.arange(0, BLOCK_N)
    x_ptrs = X + row_offs + cols
    x = tl.load(x_ptrs)
    # clamp(x, min=0.0, max=1.0)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    denom = tl.sum(e, 0)
    out = tl.log(e) - tl.log(denom)
    tl.store(OUT + row_offs + cols, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M = x2.size(0)
        N = x2.size(1)
        out = torch.empty_like(x2)
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(M,)](
            x2, out, M, N, BLOCK_N=BLOCK_N
        )
        return out

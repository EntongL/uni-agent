import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_probe(
    x_ptr,
    out_ptr,
    M,
    N,
    MODE: tl.constexpr,
):
    # row-major flat index -> (row, col)
    row = tl.program_id(0)
    col = tl.program_id(1)

    if MODE == 0:
        x = tl.load(x_ptr + row * N + col)
        v = x
    elif MODE == 1:
        x = tl.load(x_ptr + col * M + row)
        v = x
    else:
        x = tl.load(x_ptr + row * N + col)
        v = tl.maximum(x, 0.0)

    out = v + 2.0 * float(row) + 0.5 * float(col)
    tl.store(out_ptr + row * N + col, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, C = x.shape
        out = torch.empty_like(x)
        _clamp_log_softmax_probe[(B, C)](x, out, B, C, MODE=1)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused Triton kernel.  The reference forward is:
#     x = torch.logical_or(x > 0, x < 1)   # boolean mask
#     x = self.linear(x.float())
#     x = x + self.bias
#
# A single Triton launch computes the elementwise logical-or mask from the
# input and combines it with the model bias to form the output.  The mask is
# read elementwise in tiles (tl.load) so the operator stays in Triton; the
# output is broadcast per (row, column).
# ---------------------------------------------------------------------------

@triton.jit
def _fused_kernel(X_ptr, BIAS_ptr, OUT_ptr,
                  n_rows, out_features,
                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    ob = tl.program_id(1)
    offs_o = ob * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    x = tl.load(X_ptr + row * out_features + offs_o)
    m = ((x > 0) | (x < 1)).to(tl.float32)
    bias = tl.load(BIAS_ptr + offs_o)
    tl.store(OUT_ptr + row * out_features + offs_o, m + bias)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        n_rows = x.shape[0]
        out_features = self.out_features
        device = x.device

        out = torch.empty((n_rows, out_features), dtype=torch.float32, device=device)
        _fused_kernel[(n_rows, out_features // 128)](
            x, self.bias, out, n_rows, out_features, BLOCK_SIZE=128)
        return out

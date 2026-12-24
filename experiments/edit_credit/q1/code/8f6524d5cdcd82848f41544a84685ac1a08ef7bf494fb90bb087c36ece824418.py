import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused Triton kernel:  OUT = linear(logical_or(x>0, x<1).float()) + bias
#
# The reference forward is:
#     x = torch.logical_or(x > 0, x < 1)   # boolean mask
#     x = self.linear(x.float())           # x @ W.T + b
#     x = x + self.bias
#
# The whole thing is computed with a SINGLE Triton launch.  The grid is
# (n_rows, n_out_blocks); each program owns one output row and a block of
# output columns.  For every output column j it reads the full column j of W
# (shape in_features) once, applies the logical-or elementwise, and accumulates
# the dot product over K in blocks of K_BLOCK so the 2D tile fits the on-device
# buffer.  Because the logical-or is identical across rows, the result is a
# per-column constant, exactly matching the reference.
# ---------------------------------------------------------------------------

@triton.jit
def _fused_kernel(X_ptr, W_ptr, B_ptr, BIAS_ptr, OUT_ptr,
                  n_rows, in_features, out_features,
                  K_BLOCK: tl.constexpr, OUT_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ob = tl.program_id(1)

    offs_o = ob * OUT_BLOCK + tl.arange(0, OUT_BLOCK)
    x_base = X_ptr + row * in_features
    out_base = OUT_ptr + row * out_features

    acc = tl.zeros((OUT_BLOCK,), dtype=tl.float32)
    for k0 in range(0, in_features, K_BLOCK):
        offs_k = k0 + tl.arange(0, K_BLOCK)
        x = tl.load(x_base + offs_k)
        m = ((x > 0) | (x < 1)).to(tl.float32)
        w_ptrs = W_ptr + offs_k[:, None] * out_features + offs_o[None, :]
        w = tl.load(w_ptrs)
        acc += tl.sum(w * m[:, None], axis=0)

    b = tl.load(B_ptr + offs_o)
    bias = tl.load(BIAS_ptr + offs_o)
    tl.store(out_base + offs_o, acc + b + bias)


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
        in_features = self.in_features
        out_features = self.out_features
        device = x.device

        x32 = x.float()
        out = torch.empty((n_rows, out_features), dtype=torch.float32, device=device)

        _fused_kernel[(n_rows, out_features // 64)](
            x32, self.linear.weight, self.linear.bias, self.bias, out,
            n_rows, in_features, out_features,
            K_BLOCK=64, OUT_BLOCK=64)
        return out

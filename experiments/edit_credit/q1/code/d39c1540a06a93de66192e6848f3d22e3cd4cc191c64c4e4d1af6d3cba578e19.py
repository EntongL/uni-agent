import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# The reference computes  y = tanh(Linear(x))  and then returns the globally
# ascending-sorted 1-D values.  The sort is a single, whole-array operation:
# it is a permutation of the (already computed) values, so it is order
# independent and therefore exactly reproducible.
#
# The heavy GEMM (Linear) and the elementwise tanh are kept as their exact
# aten equivalents (same weights, same device) so they match the reference
# bit-for-bit.  The whole flattened value vector is then handed to a single
# Triton program that performs the ascending sort entirely on the device with
# the native block primitive ``tl.sort``.  No integer / bit-manipulation of
# float32 is used, and the grid is a fixed (1,) launch -- no host-side min /
# max / while is needed.
# ---------------------------------------------------------------------------
@triton.jit
def _sort_ascending_kernel(Y, S: tl.constexpr):
    offs = tl.arange(0, S)
    y = tl.load(Y + offs)
    y = tl.sort(y)
    tl.store(Y + offs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Identical submodule / attribute layout to the reference so the
        # harness initialises it the same way; the aten GEMM below then
        # reproduces the reference Linear exactly.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        dev = x.device

        # ---- Linear: exact aten GEMM with the shared weights/bias ----
        y = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)

        # ---- tanh: elementwise, fp32 ----
        y = torch.tanh(y)

        # ---- global ascending sort, fully in Triton ----
        flat = y.reshape(-1).contiguous()
        S = flat.numel()
        _sort_ascending_kernel[(1,)](flat, S=S)

        return flat

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(idx_ptr, w_ptr, b_ptr, out_ptr,
                                E,
                                BLOCK_E: tl.constexpr):
    # Each program computes one output row.  one_hot(x, C)[r, c] = (c == idx[r]),
    # so (one_hot @ W + b)[r, e] = W[idx[r], e] + b[e] exactly (the one-hot
    # collapses the matmul to a single selected weight row).
    row = tl.program_id(0)
    c = tl.load(idx_ptr + row)
    e = tl.arange(0, BLOCK_E)
    col = tl.load(w_ptr + c * E + e)      # selected weight row (E,)
    bias = tl.load(b_ptr + e)             # bias (E,)
    acc = col + bias
    acc = tl.maximum(acc, 0.0)            # ReLU
    tl.store(out_ptr + row * E + e, acc)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        # Same operator as the reference: one-hot -> float -> Linear -> ReLU.
        # The reference builds nn.Linear(classes, embedding_dim) with default init
        # (kaiming_uniform a=sqrt(5) weight, uniform(-1/sqrt(C),1/sqrt(C)) bias).
        # We keep an equivalent nn.Linear so self.linear.weight/bias are exactly the
        # reference's W/b, and fuse one_hot+Linear+ReLU into a single Triton kernel
        # that consumes those tensors (forward does the operator math in Triton).
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        E = self.embedding_dim
        W = self.linear.weight          # (C, E)
        b = self.linear.bias            # (E,)
        N = x.shape[0]
        out = torch.empty((N, E), dtype=torch.float32, device=x.device)
        BLOCK_E = triton.next_power_of_2(E)
        _one_hot_linear_relu_kernel[(N,)](x, W, b, out, E, BLOCK_E=BLOCK_E)
        return out

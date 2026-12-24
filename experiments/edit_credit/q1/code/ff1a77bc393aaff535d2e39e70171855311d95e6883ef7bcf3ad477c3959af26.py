"""Ascend (BiSheng) Triton candidate for:
    F.one_hot(x, C).float()  ->  nn.Linear(C, E)  ->  nn.ReLU
(reference wraps Linear+ReLU in nn.Sequential).

Operator:  out = ReLU(one_hot(x) @ W^T + bias),  one_hot(x) a [B, C] float32
matrix (one-hot of a [B] index tensor).  Each one-hot row is a unit vector, so
per-output the value is exactly  out[b, e] = W[e, cls[b]] + bias[e]  then ReLU
-- bit-for-bit equal to the reference torch computation.

Implemented as one real Triton kernel using tl.load / tl.store only.  On the
BiSheng backend a 2D gather tile (or tl.dot matmul) is split across warps and
multi-buffered, overflowing the 1572864-bit on-chip local-UB budget.  So each
program handles ONE output row: it loads the single scalar class index and one
contiguous [E] weight row + [E] bias, adds, ReLU, and stores a contiguous [E]
row.  That is a uniform contiguous access with no gather / no tl.dot, keeping
on-chip usage minimal while preserving the real Triton load/store path.
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    IDX,        # [B] int32 class indices
    W,          # [E, C] weight, row-major (Linear.out_features, in_features)
    BIAS,       # [E]
    OUT,        # [B, E] float32
    C, E,
    BE: tl.constexpr,
):
    b = tl.program_id(0)

    e = tl.arange(0, BE)
    emask = e < E

    cls = tl.load(IDX + b)                                   # scalar int32
    # one_hot row b is a unit vector at column cls  ->  selected weight column:
    wcol = tl.load(W + e * C + cls, mask=emask, other=0.0)   # [BE] contiguous
    bias = tl.load(BIAS + e, mask=emask, other=0.0)          # [BE] contiguous

    acc = tl.maximum(wcol + bias, 0.0)                       # Linear + ReLU

    tl.store(OUT + b * E + e, acc, mask=emask)               # contiguous [E] row


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        # Rebuild the reference nn.Sequential(nn.Linear, nn.ReLU) so the Linear
        # parameters exist as buffers (evaluator calls .npu(...) before forward;
        # the real forward runs the Triton kernel above).
        if len(args) >= 2:
            classes, embedding_dim = int(args[0]), int(args[1])
        else:
            classes, embedding_dim = 10, 512
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        device = x.device
        x = x.contiguous().to(torch.int32)
        B = int(x.shape[0])
        C = int(self.seq[0].in_features)
        E = int(self.seq[0].out_features)

        W = self.seq[0].weight.detach().to(torch.float32).contiguous()  # [E, C]
        b = self.seq[0].bias.detach().to(torch.float32).contiguous()    # [E]
        out = torch.empty((B, E), dtype=torch.float32, device=device)

        BE = _next_pow2(E)
        grid = (B,)
        _onehot_linear_relu_kernel[grid](x, W, b, out, C, E, BE=BE)
        return out

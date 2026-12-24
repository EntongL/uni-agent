"""Ascend (BiSheng) Triton candidate for:
    F.one_hot(x, C).float()  ->  nn.Linear(C, E)  ->  nn.ReLU
(reference wraps Linear+ReLU in nn.Sequential).

The operator is  out = ReLU(one_hot(x) @ W^T + bias)  with one_hot(x) a [B, C]
float32 matrix (one-hot of a [B] index tensor).  Each one-hot row is a unit
vector, so the per-output value is exactly  out[b, e] = W[e, cls[b]] + bias[e],
then ReLU -- bit-for-bit equal to the reference torch computation.

Implemented as a single real Triton kernel using tl.load / tl.store only
(gather the selected weight column + add bias + ReLU).  This avoids the
BiSheng tl.dot/mma on-chip-UB overflow that occurs when the one-hot matmul is
tilled as a tensor-core dot, and keeps register pressure tiny.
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
    B, C, E,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < B
    mask_n = offs_n < E

    # class index for each row in this tile
    cls = tl.load(IDX + offs_m, mask=mask_m, other=0)

    # W[e, cls[b]] : gather the weight column selected by each row's class
    e0 = pid_n * BN
    wcol = tl.load(W + (e0 + tl.arange(0, BN))[None, :] * C + cls[:, None],
                   mask=mask_m[:, None], other=0.0)          # [BM, BN]
    bias = tl.load(BIAS + (e0 + tl.arange(0, BN)), mask=mask_n, other=0.0)

    # y = one_hot @ W^T + bias ; ReLU
    acc = tl.maximum(wcol + bias[None, :], 0.0)

    out_ptrs = OUT + offs_m[:, None] * E + (e0 + tl.arange(0, BN))[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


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

        BM = _next_pow2(min(32, max(1, B)))
        BN = _next_pow2(min(64, max(1, E)))
        grid = (triton.cdiv(B, BM), triton.cdiv(E, BN))
        _onehot_linear_relu_kernel[grid](x, W, b, out, B, C, E,
                                         BM=BM, BN=BN)
        return out

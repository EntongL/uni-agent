import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_hardtanh_linear_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                                  in_features, out_features,
                                  BM: tl.constexpr, BN: tl.constexpr):
    # x: [batch, in_features] already hardtanh-clamped externally or here
    # w: [out_features, in_features], bias: [out_features]
    # out: [batch, out_features]
    # Each program handles a tile of [BM, BN] of the output
    pid = tl.program_id(0)
    num_bn = out_features // BN
    pid_m = pid // num_bn
    pid_n = pid % num_bn

    # row indices
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)

    # load x tile: [BM, in_features] in chunks
    # x is [batch, in_features], we need x[rows, :] @ w[cols, :].T
    # w is [out_features, in_features], so w[cols, :] is [BN, in_features]
    # result = x[rows,:] @ w[cols,:].T = sum over in_features

    # Load x in tiles along in_features
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, in_features, 64):
        x_tile = tl.load(x_ptr + rows[:, None] * in_features + (k + tl.arange(0, 64))[None, :],
                         mask=rows[:, None] < x_ptr.shape[0], other=0.0)
        # clamp to [0,1] for hardtanh
        x_tile = tl.minimum(tl.maximum(x_tile, 0.0), 1.0)
        w_tile = tl.load(w_ptr + (cols[:, None] * in_features) + (k + tl.arange(0, 64))[None, :],
                         mask=(k + tl.arange(0, 64))[None, :] < in_features, other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add bias
    bias = tl.load(bias_ptr + cols)
    acc += bias[None, :]

    # store
    tl.store(out_ptr + rows[:, None] * out_features + cols[None, :], acc,
             mask=rows[:, None] < out_ptr.shape[0])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Match reference: linear layer with same init
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # Get weight and bias from the linear layer
        w = self.linear.weight  # [out_features, in_features]
        bias = self.linear.bias  # [out_features]

        batch = x.shape[0]
        out = torch.empty((batch, self.out_features), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 32
        grid = ((batch // BM) * (self.out_features // BN),)

        _fused_hardtanh_linear_kernel[grid](
            x, w, bias, out,
            self.in_features, self.out_features,
            BM=BM, BN=BN,
        )
        return out

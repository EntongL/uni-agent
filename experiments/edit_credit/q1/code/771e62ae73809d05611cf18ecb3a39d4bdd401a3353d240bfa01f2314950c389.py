import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_exp_clip_kernel(
    X,            # *fp, [M, K] input (row major)
    W,            # *fp, [N, K] weight (row major), y = x @ W^T + b
    B,            # *fp, [N] bias
    Y,            # *fp, [M, N] output
    M, N, K,
    exp_scale,    # fp scalar
    clip_value,   # fp scalar
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm_ok = rm < M
    rn_ok = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for k0 in tl.range(0, tl.cdiv(K, BLOCK_K)):
        rk = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
        rk_ok = rk < K
        a_ptrs = X + rm[:, None] * K + rk[None, :]
        b_ptrs = W + rn[:, None] * K + rk[None, :]
        a = tl.load(a_ptrs, mask=rm_ok[:, None] & rk_ok[None, :], other=0.0)
        bmat = tl.load(b_ptrs, mask=rn_ok[:, None] & rk_ok[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(bmat))

    bias = tl.load(B + rn, mask=rn_ok, other=0.0)
    acc = acc + bias[None, :]

    e = tl.exp(acc.to(tl.float32) * exp_scale)
    e = tl.maximum(e, 0.0)
    e = tl.minimum(e, clip_value)

    out_ptrs = Y + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, e.to(Y.dtype.element_ty), mask=rm_ok[:, None] & rn_ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clip_value, exp_scale):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features
        self.clip_value = float(clip_value)
        self.exp_scale = float(exp_scale)

    def forward(self, x):
        weight = self.linear.weight   # [N, K]
        bias = self.linear.bias       # [N]
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Fixed tiles for this episode's shapes (M=16, N=256, K=512).
        # tl.dot needs tile dims >= 16 and powers of two; BK divides K.
        BM = 16
        BN = 64
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_exp_clip_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            self.exp_scale, self.clip_value,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out

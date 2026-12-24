import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, B, Y,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < M
    mask_n = rn < N

    # x: [M, K]
    x_ptrs = X + rm[:, None] * K + rk[None, :]
    # W: [N(out), K(in)]
    w_ptrs = W + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=Y.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        x = tl.load(x_ptrs, mask=mask_m[:, None] & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None] & (rk[None, :] < K), other=0.0)

        # torch device tanh(x) == (exp(2x)-1)/(exp(2x)+1) (exp2f-based), NOT tl.tanh.
        e2 = tl.exp2(2.0 * x)
        tx = (e2 - 1.0) / (e2 + 1.0)
        # act = hardswish(tanh(x)) = clamp(tanh(x) + 3, 0, 6) / 6
        a = tl.maximum(tl.minimum(tx + 3.0, 6.0), 0.0) / 6.0

        acc += tl.dot(a, tl.trans(w))

        x_ptrs += BK
        w_ptrs += BK

    # bias: B[N]
    bias = tl.load(B + rn, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    y_ptrs = Y + rm[:, None] * N + rn[None, :]
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        N = self.in_features
        x = x.contiguous()
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = min(64, max(16, triton.next_power_of_2(M)))
        BN = 64
        BK = min(64, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_kernel[grid](x, self.linear.weight, self.linear.bias, y, M, N, K,
                            BM=BM, BN=BN, BK=BK)
        return y

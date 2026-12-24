import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :])
        b = tl.load(w_ptr + rn[None, :] * K + rk[:, None])
        acc = tl.dot(a, b, acc)

    bias = tl.load(b_ptr + rn)
    lin = acc + bias[None, :]

    # Fused ELU (alpha=1.0): out = x if x > 0 else exp(x) - 1
    elu = tl.where(lin > 0.0, lin, tl.exp(lin) - 1.0)

    # Fused HardShrink (lambda=0.5): out = x if |x| > 0.5 else 0
    hs = tl.where(tl.abs(elu) > 0.5, elu, 0.0)

    out = hs.to(out_ptr.dtype.element_ty)
    mask_m = rm[:, None] < M
    mask_n = rn[None, :] < N
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], out, mask=mask_m & mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Mirror the reference nn.Linear initialization exactly so that after
        # KernelGYM copies the reference parameter state (via .npu / state
        # load) the weight and bias are numerically identical to the golden run.
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_elu_hardshrink_kernel[grid](
            x, w, bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out

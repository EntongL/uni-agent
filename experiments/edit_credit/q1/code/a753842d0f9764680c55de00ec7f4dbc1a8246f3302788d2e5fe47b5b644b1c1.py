import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hw_linear(x_ptr, w_ptr, b_ptr, out_ptr,
                          M, N, K,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Fused: out = Linear(Hardswish(Tanh(x)))  i.e.  out[m,n] = sum_k h[m,k]*W[n,k] + B[n]
    where h[m,k] = hardswish(tanh(x[m,k])) = t*clamp(t+3,0,6)/6 with t=tanh(x[m,k]).
    Weight W has shape (N, K); we load W[n, k] tiles transposed to (BK, BN).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_m = rm < M
    rk0 = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + rk0
        # load x tile (BM, BK), apply tanh then hardswish
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                    mask=mask_m[:, None], other=0.0)
        t = tl.math.tanh(a)
        h = t * tl.clamp(t + 3.0, 0.0, 6.0) / 6.0
        # load W tile (BN, BK) then transpose to (BK, BN)
        wt = tl.load(w_ptr + rn[None, :] * K + rk[:, None],
                     mask=(rk[:, None] < K), other=0.0)
        acc = tl.dot(h, wt, acc)

    bias = tl.load(b_ptr + rn)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features
        # Same parameter initialization as the reference nn.Linear (kaiming_uniform
        # weight, uniform bias) -- produced via nn.Linear so init math matches exactly.
        self.linear = nn.Linear(in_features, in_features)
        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = x.shape[1]
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = min(64, max(16, triton.next_power_of_2(M)))
        BN = min(64, max(16, triton.next_power_of_2(N)))
        BK = min(64, max(16, triton.next_power_of_2(K)))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_tanh_hw_linear[grid](x, self.weight, self.bias, out,
                                    M, N, K, BM=BM, BN=BN, BK=BK)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [128]

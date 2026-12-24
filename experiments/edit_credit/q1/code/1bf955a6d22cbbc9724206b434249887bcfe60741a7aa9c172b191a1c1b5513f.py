import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_max_softplus_kernel(
    X_ptr,          # (M, K)  row-major, contiguous
    W_ptr,          # (N, K)  weight, row-major, contiguous
    B_ptr,          # (N,)    bias, contiguous
    C_ptr,          # (M, N)  output, row-major, contiguous
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)

    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
    w_ptrs = W_ptr + (offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk)

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    b_bias = tl.load(B_ptr + offs_n)
    acc = acc + b_bias[None, :]

    # y = softplus(max(z, 0)) = log(1 + exp(max(z, 0)))
    m = tl.maximum(acc, 0.0)
    e = tl.exp(m)
    out = tl.log(1.0 + e)

    c_ptrs = C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()
        self._in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        w = self.linear1.weight
        b = self.linear1.bias
        M, K = x.shape
        N = self.linear1.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16 if M <= 16 else 32
        BN = 32
        BK = 32
        GROUP_M = 8
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_max_softplus_kernel[grid](
            x, w, b, out,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
        )
        return out


if __name__ == "__main__":
    import torch.nn.functional as F
    import torch.nn as _nn

    class _Ref(_nn.Module):
        def __init__(self, in_features):
            super().__init__()
            self.linear1 = _nn.Linear(in_features, 512)
            self.softplus = _nn.Softplus()

        def forward(self, x):
            x = self.linear1(x)
            x = torch.maximum(x, torch.zeros_like(x))
            x = self.softplus(x)
            return x

    ref = _Ref(128).eval()
    cand = ModelNew(128).eval()
    with torch.no_grad():
        cand.linear1.weight.copy_(ref.linear1.weight)
        cand.linear1.bias.copy_(ref.linear1.bias)
    xi = torch.randn(64, 128)
    with torch.no_grad():
        r = ref(xi)
        c = cand(xi)
    print("max abs diff:", (r - c).abs().max().item())
    print("torch.allclose:", torch.allclose(r, c, atol=1e-5))

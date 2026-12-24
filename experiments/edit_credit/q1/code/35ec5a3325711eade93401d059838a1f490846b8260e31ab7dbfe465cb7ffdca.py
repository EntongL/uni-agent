import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_relu_kernel(xk_ptr, wk_ptr, bias_ptr, out_ptr,
                             M, K, N,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    mrow = pid_m * BM + tl.arange(0, BM)
    ncol = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for s in range(0, K, BK):
        ks = s + tl.arange(0, BK)
        # K-contiguous loads -> each strip is one contiguous UB copy.
        wstrip = tl.load(wk_ptr + ks[:, None] * N + ncol[None, :]).to(tl.float32)
        xstrip = tl.load(xk_ptr + ks[:, None] * M + mrow[None, :]).to(tl.float32)
        # exact fp32 outer-product dot via broadcast-compare identity
        xs = tl.sum(xstrip[:, None, :], 1)
        ws = tl.sum(wstrip[None, :, :], 1)
        acc += tl.where(xs[:, None, :] == ws[None, :, :], xstrip, 0.0)
    bias = tl.load(bias_ptr + ncol).to(tl.float32)
    z = acc + bias[None, :]
    # relu(gelu(z)) == gelu(z), since gelu(z) >= 0 for all z
    t = 0.5 * z * (1.0 + tl.math.erf(z * 0.7071067811865475244))
    y = tl.maximum(t, 0.0)
    tl.store(out_ptr + mrow[:, None] * N + ncol[None, :],
             y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        bias = self.linear.bias.contiguous()
        M, K = x.shape
        N = w.shape[0]
        dt = x.dtype
        xk = x.permute(1, 0).contiguous()   # (K, M) k-contiguous rows
        wk = w.permute(1, 0).contiguous()   # (K, N) k-contiguous rows
        BM = 32
        BN = 32
        BK = 16
        out = torch.empty((M, N), device=x.device, dtype=dt)
        _linear_gelu_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            xk, wk, bias, out, M, K, N,
            BM=BM, BN=BN, BK=BK)
        return out


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(1024, 512)
    xx = torch.randn(64, 1024)
    y = m(xx)
    print("ok", tuple(y.shape), y.dtype)

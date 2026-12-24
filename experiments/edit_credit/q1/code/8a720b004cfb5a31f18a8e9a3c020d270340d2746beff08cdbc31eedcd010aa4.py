import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_relu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr,
                             BK: tl.constexpr, COMPUTE_F32: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        if COMPUTE_F32:
            acc += tl.dot(a.to(tl.float32), tl.trans(b).to(tl.float32))
        else:
            acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(bias_ptr + offs_n).to(tl.float32)
    z = acc + bias[None, :]
    # relu(gelu(z)) == gelu(z) since gelu(z) >= 0 for all z
    t = 0.5 * z * (1.0 + tl.math.erf(z * 0.7071067811865475244))
    y = tl.maximum(t, 0.0)
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty))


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
        dev = x.device
        dt = x.dtype

        out = torch.empty((M, N), device=dev, dtype=dt)
        COMPUTE_F32 = (dt in (torch.float16, torch.bfloat16))

        BM = 32
        BN = 32
        BK = 16
        _linear_gelu_relu_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, bias, out, M, N, K,
            BM=BM, BN=BN, BK=BK, COMPUTE_F32=COMPUTE_F32)
        return out


if __name__ == "__main__":
    import torch.nn.functional as F
    m = ModelNew(1024, 512)
    xx = torch.randn(64, 1024)
    y = m(xx)
    print("ok", tuple(y.shape), y.dtype)

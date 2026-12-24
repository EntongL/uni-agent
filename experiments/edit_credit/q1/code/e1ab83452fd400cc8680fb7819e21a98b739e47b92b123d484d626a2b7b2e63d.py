import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hard_tanh(x):
    return tl.maximum(tl.minimum(x, 1.0), 0.0)


@triton.jit
def _linear_row_kernel(x_ptr, w_ptr, b_ptr, out_ptr, K,
                       BK: tl.constexpr):
    # One program per (row m, feature n). out[m,n] = sum_k x[m,k]*w[n,k] + b[n].
    m = tl.program_id(0)
    n = tl.program_id(1)
    x_row = x_ptr + m * K
    w_row = w_ptr + n * K
    acc = tl.zeros((BK,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        xv = tl.load(x_row + kk)
        wv = tl.load(w_row + kk)
        acc = tl.where(kk < K, acc, 0.0)
        acc += tl.where(kk < K, xv * wv, 0.0)
    s = tl.sum(acc)
    b = tl.load(b_ptr + n)
    o = _hard_tanh(s + b)
    tl.store(out_ptr + m * K + n, o)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        w = torch.empty((out_features, in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        b = torch.empty((out_features,), dtype=torch.float32)
        bound = (1.0 / max(1, in_features)) ** 0.5
        nn.init.uniform_(b, -bound, bound)
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)

    def forward(self, x):
        x = x.reshape(-1, self.in_features)
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (M, K)
        _linear_row_kernel[grid](x, self.weight, self.bias, out, K, BK=BK)
        return out


if __name__ == "__main__":
    m = ModelNew(1024, 512)
    xi = torch.randn(128, 1024)
    print(m(xi).shape)

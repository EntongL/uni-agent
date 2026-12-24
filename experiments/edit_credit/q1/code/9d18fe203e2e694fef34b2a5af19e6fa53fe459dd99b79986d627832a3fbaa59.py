import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(X, W, B, Y, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rm = tl.max_contiguous(tl.multiple_of(rm, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        x_ptrs = X + rm[:, None] * K + rk[None, :]
        w_ptrs = W + rn[None, :] * K + rk[:, None]
        x = tl.load(x_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(rn[None, :] < N) & (rk[:, None] < K), other=0.0)
        acc += tl.dot(x, w)
    b = tl.load(B + rn, mask=rn < N, other=0.0)
    acc += b[None, :]
    acc = tl.math.tanh(acc)
    y_ptrs = Y + rm[:, None] * N + rn[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = self.out_features
        x2d = x.contiguous()
        y = torch.empty((M, N), device=x.device, dtype=x2d.dtype)
        BM = min(32, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x2d, weight, bias, y, M, N, K,
                                  BM=BM, BN=BN, BK=BK)
        flat = y.reshape(-1)
        vals = torch.sort(flat).values
        return vals.reshape(M, N)


if __name__ == "__main__":
    in_features = 1024
    out_features = 512
    batch_size = 32
    x = torch.randn(batch_size, in_features)
    ref = Model(in_features, out_features)
    new = ModelNew(in_features, out_features)
    # copy weights so comparison is against identical parameters
    new.load_state_dict(ref.state_dict())
    with torch.no_grad():
        r = ref(x)
        n = new(x)
    print("shape", r.shape, n.shape)
    print("max abs diff", (r - n).abs().max().item())

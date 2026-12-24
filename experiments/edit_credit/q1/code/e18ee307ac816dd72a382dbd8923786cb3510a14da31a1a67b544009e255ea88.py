import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(X, W, B, Y, M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    num_tiles = tl.cdiv(M, BM) * tl.cdiv(N, BN)
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    while pid < num_tiles:
        pid_m = pid // tl.cdiv(N, BN)
        pid_n = pid % tl.cdiv(N, BN)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rm_mask = rm < M
        rn_mask = rn < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            rk = k + tl.arange(0, BK)
            rk_mask = rk < K
            x = tl.load(X + rm[:, None] * K + rk[None, :],
                        mask=rm_mask[:, None] & rk_mask[None, :], other=0.0)
            w = tl.load(W + rn[None, :] * K + rk[:, None],
                        mask=rn_mask[None, :] & rk_mask[:, None], other=0.0)
            acc = tl.dot(x, w, acc)
        b = tl.load(B + rn, mask=rn_mask, other=0.0).to(tl.float32)
        acc += b[None, :]
        acc = tl.math.tanh(acc)
        tl.store(Y + rm[:, None] * N + rn[None, :], acc.to(Y.dtype.element_ty),
                 mask=rm_mask[:, None] & rn_mask[None, :])
        pid += num_pid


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
        BM = 32
        BN = 32
        BK = 32
        _linear_tanh_kernel[(256,)](x2d, weight, bias, y, M, N, K,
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
    new.load_state_dict(ref.state_dict())
    with torch.no_grad():
        r = ref(x)
        n = new(x)
    print("shape", r.shape, n.shape)
    print("max abs diff", (r - n).abs().max().item())

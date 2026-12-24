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


@triton.jit
def _histogram_kernel(F, C, NB: tl.constexpr):
    nb = tl.num_programs(0)
    pid = tl.program_id(0)
    while pid < nb:
        b0 = pid * NB
        b1 = tl.minimum(b0 + NB, NB)
        idx = b0 + tl.arange(0, NB)
        v = tl.load(F + idx, mask=idx < b1, other=1e30)
        m = tl.minimum(tl.maximum(v, -1.0), 1.0)
        b = tl.minimum(((m + 1.0) * 0.5 * 1024.0).to(tl.int32), 1023)
        cmask = (idx >= b0) & (idx < b1)
        tl.atomic_add(C + b, 1, mask=cmask)
        pid += nb


@triton.jit
def _scatter_kernel(F, C, S, NB: tl.constexpr):
    nb = tl.num_programs(0)
    pid = tl.program_id(0)
    while pid < nb:
        b0 = pid * NB
        b1 = tl.minimum(b0 + NB, NB)
        idx = b0 + tl.arange(0, NB)
        v = tl.load(F + idx, mask=idx < b1, other=1e30)
        m = tl.minimum(tl.maximum(v, -1.0), 1.0)
        b = tl.minimum(((m + 1.0) * 0.5 * 1024.0).to(tl.int32), 1023)
        c = tl.load(C + b)
        cmask = (idx >= b0) & (idx < b1)
        tl.store(S + c, m.to(S.dtype.element_ty), mask=cmask)
        pid += nb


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
        _linear_tanh_kernel[(256,)](x2d, weight, bias, y, M, N, K,
                                    BM=32, BN=32, BK=32)
        flat = y.reshape(-1)
        numel = flat.numel()
        c = torch.zeros(1024, device=x.device, dtype=torch.int32)
        _histogram_kernel[(256,)](flat, c, NB=64)
        cum = torch.cumsum(c, dim=0)
        s = torch.empty((numel,), device=x.device, dtype=x2d.dtype)
        _scatter_kernel[(256,)](flat, cum, s, NB=64)
        return s.reshape(M, N)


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

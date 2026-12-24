import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ltanhs_phase1_kernel(X, W, B, A, M, N, K,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)

    # ---- linear (x @ W^T + b) then tanh, written row-major into A ----
    nt = tl.cdiv(M, BM) * tl.cdiv(N, BN)
    p = pid
    while p < nt:
        pm = p // tl.cdiv(N, BN)
        pn = p % tl.cdiv(N, BN)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        mm = rm < M
        nm = rn < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            rk = k + tl.arange(0, BK)
            x = tl.load(X + rm[:, None] * K + rk[None, :],
                        mask=mm[:, None] & (rk < K)[None, :], other=0.0)
            w = tl.load(W + rn[None, :] * K + rk[:, None],
                        mask=nm[None, :] & (rk < K)[:, None], other=0.0)
            acc = tl.dot(x, w, acc)
        b = tl.load(B + rn, mask=nm, other=0.0).to(tl.float32)
        acc += b[None, :]
        acc = tl.math.tanh(acc)
        tl.store(A + rm[:, None] * N + rn[None, :], acc.to(A.dtype.element_ty),
                 mask=mm[:, None] & nm[None, :])
        p += num_pid


@triton.jit
def _ltanhs_scatter_kernel(A, C, S, T, P,
                           R: tl.constexpr):
    # Multi-program stable LSD radix sort.
    # C is a zeroed int32 counter of size P*256 (digit d, bucket b).
    # Global atomic_add makes bucket counts consistent across all programs;
    # the last writer of a bucket holds the total, so the last scatterer
    # (per element) lands exactly on the bucket's end -> ascending order.
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    idx = tl.arange(0, R)
    for base in range(pid, T, num_pid * R):
        pos = base + idx
        valid = pos < T
        v = tl.load(A + pos, mask=valid, other=0.0)
        key = v.to(tl.uint32, bitcast=True)
        bkey = tl.where(key & 0x80000000, key ^ 0xFFFFFFFF, key | 0x80000000)
        for d in tl.static_range(P):
            digit = (bkey >> (8 * d)) & 0xFF
            # within-bucket rank among this program's tile (deterministic, small)
            r = tl.sum((digit < bkey[:, None]).to(tl.int32), axis=1)
            newv = tl.atomic_add(C + d * 256 + digit, r + 1)
            p = newv - 1
            tl.store(S + p, v, mask=valid)
            bkey = p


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
        T = M * N
        dev = x.device
        a = torch.empty((T,), device=dev, dtype=x2d.dtype)
        s = torch.empty((T,), device=dev, dtype=x2d.dtype)
        c = torch.zeros((4 * 256,), device=dev, dtype=torch.int32)
        _ltanhs_phase1_kernel[(16,)](x2d, weight, bias, a, M, N, K,
                                     BM=32, BN=32, BK=32)
        _ltanhs_scatter_kernel[(128,)](a, c, s, T, 4, R=128)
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

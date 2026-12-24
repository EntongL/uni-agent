import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_sort_kernel(X, W, B, S, M, N, K, T,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                             CB: tl.constexpr, R: tl.constexpr):
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)

    # ---- Phase 1: linear (x @ W^T + b) then tanh, written row-major ----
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
        tl.store(S + rm[:, None] * N + rn[None, :], acc.to(S.dtype.element_ty),
                 mask=mm[:, None] & nm[None, :])
        p += num_pid

    # ---- Phase 2: single-program in-register radix sort of all T values ----
    if pid == 0:
        for base in range(0, T, R):
            idx = base + tl.arange(0, R)
            valid = idx < T
            v = tl.load(S + idx, mask=valid, other=0.0)
            key = v.to(tl.uint32, bitcast=True)
            # make the key monotonically increasing with the float value
            bkey = tl.where(key & 0x80000000, key ^ 0xFFFFFFFF, key | 0x80000000)
            for d in tl.static_range(4):
                digit = (bkey >> (8 * d)) & 0xFF
                for b in tl.static_range(0, 256, CB):
                    cb = b + tl.arange(0, CB)
                    cnt = tl.sum((digit == cb).to(tl.int32), axis=0)
                    tl.store(S + base + T * d + b, cnt)
                csum = tl.zeros((256,), dtype=tl.int32)
                for b in range(0, 256, CB):
                    cb = b + tl.arange(0, CB)
                    cnt = tl.load(S + base + T * d + cb)
                    tl.store(S + base + T * d + cb, csum)
                    csum += cnt
                for b in range(0, 256, CB):
                    cb = b + tl.arange(0, CB)
                    cnt = tl.load(S + base + T * d + cb)
                    csum = tl.load(S + base + T * d + cb)
                    tl.store(S + base + T * d + cb, csum + cnt)
                for b in range(0, 256, CB):
                    cb = b + tl.arange(0, CB)
                    cnt = tl.load(S + base + T * d + cb)
                    csum = tl.load(S + base + T * d + cb)
                    tl.store(S + base + T * d + cb, cnt)
                pos = tl.load(S + base + T * d + digit)
                pos += tl.sum((digit < bkey[:, None]).to(tl.int32), axis=1)
                tl.store(S + base + pos, v, mask=valid)
                bkey = pos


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
        s = torch.empty((T,), device=x.device, dtype=x2d.dtype)
        _linear_tanh_sort_kernel[(256,)](x2d, weight, bias, s, M, N, K, T,
                                         BM=32, BN=32, BK=32, CB=64, R=1024)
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

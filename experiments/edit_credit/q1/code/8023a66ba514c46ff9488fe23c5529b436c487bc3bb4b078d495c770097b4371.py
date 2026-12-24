import torch
import triton
import triton.language as tl


@triton.jit
def _dtype_probe(x_ptr, y_ptr, o_ptr, B, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    offk = tl.arange(0, BK)
    xp = x_ptr + pid_b * (M * K) + om[:, None] * K + offk[None, :]
    yp = y_ptr + pid_b * (N * K) + on[:, None] * K + offk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.range(0, K, BK):
        a = tl.load(xp)
        b = tl.load(yp)
        acc = tl.dot(a, b.T, acc)
        xp += BK
        yp += BK
    z0 = tl.zeros((BM, BN), dtype=tl.float32)
    z1 = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.range(0, K):
        a = tl.load(x_ptr + pid_b * (M * K) + om * K + kk)
        b = tl.load(y_ptr + pid_b * (N * K) + on * K + kk)
        z0 = z0 + (a.to(tl.float32) * b.to(tl.float32))
    for kk in tl.range(0, K):
        a = tl.load(x_ptr + pid_b * (M * K) + om * K + kk)
        b = tl.load(y_ptr + pid_b * (N * K) + on * K + kk)
        z1 = z1 + (a.to(tl.float32) * b.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    o = o_ptr + pid_b * (M * N) + om[:, None] * N + on[None, :]
    s0 = tl.sum((acc != 0.0).to(tl.int32), 0)
    s1 = tl.sum((z0 != 0.0).to(tl.int32), 0)
    s2 = tl.sum((z1 != 0.0).to(tl.int32), 0)
    p = tl.sum(tl.where(acc == z0, 1, 0))
    pb = tl.sum(tl.where(acc == z1, 1, 0))
    tl.store(o + 0, pid_b)
    tl.store(o + 1, tl.num_programs(0))
    tl.store(o + 2, pid_m)
    tl.store(o + 3, pid_n)
    tl.store(o + 4, tl.sum(s0))
    tl.store(o + 5, tl.sum(s1))
    tl.store(o + 6, tl.sum(s2))
    tl.store(o + 7, p)
    tl.store(o + 8, pb)
    tl.store(o + 9, tl.min(s0))
    tl.store(o + 10, tl.max(s0))
    tl.store(o + 11, tl.min(s1))
    tl.store(o + 12, tl.max(s1))
    tl.store(o + 13, tl.min(s2))
    tl.store(o + 14, tl.max(s2))
    tl.store(o + 15, (x_ptr + 0).to(tl.uint32))
    tl.store(o + 16, (x_ptr + 1).to(tl.uint32))
    tl.store(o + 17, (y_ptr + 0).to(tl.uint32))
    tl.store(o + 18, (y_ptr + 1).to(tl.uint32))
    tl.store(o + 19, (x_ptr + 2).to(tl.uint32))
    tl.store(o + 20, (y_ptr + 2).to(tl.uint32))
    tl.store(o + 21, (y_ptr + 3).to(tl.uint32))
    tl.store(o + 22, (x_ptr + 3).to(tl.uint32))
    tl.store(o + 23, tl.sum(tl.where(acc < 0.0, 1, 0)))
    tl.store(o + 24, tl.sum(tl.where(acc > 0.0, 1, 0)))


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        _, _, N = y.shape
        out = torch.zeros((1, 1024), dtype=torch.int64, device=x.device)
        _dtype_probe[(B, triton.cdiv(M, 16), triton.cdiv(N, 16))](
            x, y, out, B, M, N, K, BM=16, BN=16, BK=8, num_warps=1)
        return out

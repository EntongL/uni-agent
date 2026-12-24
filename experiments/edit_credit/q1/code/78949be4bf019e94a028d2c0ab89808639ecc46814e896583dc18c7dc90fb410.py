import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_kernel(x_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    """Row-parallel softmax over dim=1 followed by clamp(min=0.0).

    x is contiguous [M, D]; out is contiguous [M, D].  Each program handles one
    row.  Numerically stable softmax using portable tl.max / tl.exp / tl.sum
    (no device-only intrinsics).
    """
    row = tl.program_id(0)
    base = row * D
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + base + offs, mask=mask, other=float("-inf")).to(tl.float32)

    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    p = e / s
    p = tl.maximum(p, 0.0)  # clamp(min=0.0, max=None)

    tl.store(out_ptr + base + offs, p.to(x_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _linear_kernel(p_ptr, w_ptr, b_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """out[m, n] = sum_k p[m, k] * w[n, k] + b[n]   (nn.Linear, w is [N, K]).

    p contiguous [M, K]; w contiguous [N, K]; b contiguous [N]; out contiguous
    [M, N].  Tiling GEMM with portable tl.dot (fp32).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    p_ptrs = p_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        pk = tl.load(p_ptrs).to(tl.float32)
        wk = tl.load(w_ptrs).to(tl.float32)
        acc += tl.dot(pk, tl.trans(wk))
        p_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + rn).to(tl.float32)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        M, K = x.shape
        N = self.fc.weight.shape[0]
        w = self.fc.weight
        b = self.fc.bias

        p = torch.empty_like(x)
        BLOCK_D = triton.next_power_of_2(K)
        _softmax_clamp_kernel[(M,)](x, p, K, BLOCK_D=BLOCK_D)

        out = x.new_empty((M, N))
        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_kernel[grid](p, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out

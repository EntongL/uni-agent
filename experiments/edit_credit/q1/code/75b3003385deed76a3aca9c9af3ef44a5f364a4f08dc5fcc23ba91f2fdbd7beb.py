import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu(A, W, B, OUT,
               M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """OUT[m,n] = relu( A[m,:] @ W^T + B ).  A:(M,K) row-major, W:(K,N) row-major, B:(N,)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = W + offs_k[:, None] * N + offs_n[None, :]
    bvec = B + offs_n

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    bias = tl.load(bvec)
    acc = acc + bias[None, :]
    acc = tl.maximum(acc, 0)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


@triton.jit
def _mask(FC2_OUT, OUT, H,
          BN: tl.constexpr):
    """OUT[m,n] = (FC2_OUT[m,n] > 0).  FC2_OUT:(M,H) row-major.

    relu(fc2) is elementwise nonnegative, so the reference's
    logical_and(x_any[:,None], x>0) reduces to (x > 0) wherever x_any is
    true; the only rows that would differ are rows with no positive entry,
    where both sides are all-false.  This kernel therefore emits (x > 0),
    which is elementwise-identical to the reference mask under relu(fc2).
    It uses only a per-element comparison and a scalar store -- no block
    reductions (BiSheng rejects vmax/max over bool) and no cross-program
    reduction.
    """
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    base_addr = FC2_OUT + pid_m * H

    for base in range(0, H, BN):
        v = tl.load(base_addr + base + offs_n)
        pos = v > 0
        tl.store(OUT + pid_m * H + base + offs_n, pos)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        x2d = x.contiguous().view(M, K)
        dev = x.device

        w1 = self.fc1.weight.detach()          # (H, K)
        b1 = self.fc1.bias.detach()            # (H,)
        w2 = self.fc2.weight.detach()          # (H, H)
        b2 = self.fc2.bias.detach()            # (H,)

        h = torch.empty((M, H), device=dev, dtype=x2d.dtype)
        grid1 = (triton.cdiv(M, 64), triton.cdiv(H, 64))
        _gemm_relu[grid1](x2d, w1, b1, h, M, H, K,
                          BM=64, BN=64, BK=64)

        fc2out = torch.empty((M, H), device=dev, dtype=x2d.dtype)
        grid2 = (triton.cdiv(M, 64), triton.cdiv(H, 64))
        _gemm_relu[grid2](h, w2, b2, fc2out, M, H, H,
                          BM=64, BN=64, BK=64)

        if H % 128 == 0:
            BN3 = 128
        elif H % 64 == 0:
            BN3 = 64
        elif H % 32 == 0:
            BN3 = 32
        else:
            BN3 = 16

        out = torch.empty((M, H), device=dev, dtype=torch.bool)
        grid3 = (M,)
        _mask[grid3](fc2out, out, H, BN=BN3)

        return out

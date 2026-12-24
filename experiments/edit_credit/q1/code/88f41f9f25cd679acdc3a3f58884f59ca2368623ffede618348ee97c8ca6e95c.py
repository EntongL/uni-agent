import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Kernel 1: fused Linear + tanh
#   Y[M, N] = tanh(X[M, K] @ W[N, K]^T + B[N])
# ---------------------------------------------------------------------------
@triton.jit
def _linear_tanh_kernel(X, W, B, Y,
                        M, N, K,
                        BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(B + offs_n).to(tl.float32)
    acc += b[None, :]
    acc = tl.math.tanh(acc)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty))


# ---------------------------------------------------------------------------
# Global radix sort (ascending) over the flattened output.
# Each pass handles `BITS` bits (CHUNK = 2**BITS digit values).  The work is
# split into R CTAs; each CTA does a 1-D inclusive scan over a contiguous
# segment of the source, so tl.cumsum lowers to a single cheap scan.
# ---------------------------------------------------------------------------
@triton.jit
def _radix_key_kernel(X, KEY,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs).to(tl.float32)
    bits = x.to(tl.int32, bitcast=True)
    key = bits ^ ((bits >> 31) | 0x80000000)
    tl.store(KEY + offs, key)


@triton.jit
def _radix_scatter_kernel(SRC, SRC_IDX, DST, DST_IDX,
                          N, CHUNK, DIGIT, R,
                          BLOCK: tl.constexpr):
    d = tl.program_id(0)          # which digit value this CTA handles
    r = tl.program_id(1)          # which segment this CTA handles
    seg = (N // R).to(tl.int32)
    seg_start = (r * seg).to(tl.int32)
    offs = seg_start + tl.arange(0, BLOCK)
    mask = offs < N

    v = tl.load(SRC + offs, mask=mask, other=0)
    idx = tl.load(SRC_IDX + offs, mask=mask, other=0)

    digit = (v >> DIGIT) & (CHUNK - 1)
    eq = tl.where(digit == d, 1, 0)
    c = tl.cumsum(eq, axis=0)     # 1-D inclusive prefix
    base = (d * CHUNK).to(tl.int32)
    start = tl.load(DST_IDX + d).to(tl.int32)
    dst = base + (start + c - eq)
    tl.store(DST + dst, v, mask=mask)
    tl.store(DST_IDX + dst, idx, mask=mask)

    # new bucket offset = base + start + (exclusive count in this CTA)
    excl = tl.sum(c - eq, axis=0)
    tl.store(DST_IDX + d, (base + start + excl).to(tl.int32))


@triton.jit
def _radix_init_kernel(B, NB, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NB
    tl.store(B + offs, tl.zeros((BLOCK,), dtype=tl.int32), mask=mask)


@triton.jit
def _extract_kernel(SRC, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(SRC + offs, mask=mask, other=0)
    tl.store(OUT + offs, v.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        K = self.in_features
        N = self.out_features
        M = x.shape[0]
        dtype = x.dtype
        dev = x.device

        # 1) Linear + tanh
        Y = torch.empty((M, N), dtype=dtype, device=dev)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_tanh_kernel[grid](x, w, b, Y, M, N, K,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        total = M * N
        if total <= 1:
            return Y

        # 2) global radix sort of flattened Y (8 passes x 4 bits = 32 bits)
        yflat = Y.reshape(-1)
        KEY = torch.empty((total,), dtype=torch.int32, device=dev)
        _radix_key_kernel[(triton.cdiv(total, 256),)](yflat, KEY, BLOCK=256)

        BITS = 4
        CHUNK = 1 << BITS
        NB = 1 << 32
        R = (total + 255) // 256
        SRC = KEY
        SRC_IDX = torch.arange(total, dtype=torch.int32, device=dev)
        DST = torch.empty_like(SRC)
        DST_IDX = torch.empty_like(SRC_IDX)

        B0 = torch.empty((NB,), dtype=torch.int32, device=dev)
        _radix_init_kernel[(triton.cdiv(NB, 256),)](B0, NB, BLOCK=256)

        SB = 256
        for dig in range(28, -1, -4):
            _radix_scatter_kernel[(CHUNK, R)](
                SRC, SRC_IDX, DST, DST_IDX, total, CHUNK, dig, R, BLOCK=SB)
            SRC, DST = DST, SRC
            SRC_IDX, DST_IDX = DST_IDX, SRC_IDX

        OUT = torch.empty((total,), dtype=dtype, device=dev)
        _extract_kernel[(triton.cdiv(total, 256),)](SRC, OUT, total, BLOCK=256)
        return OUT.reshape(M, N)


batch_size = 32
in_features = 1024
out_features = 512


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]

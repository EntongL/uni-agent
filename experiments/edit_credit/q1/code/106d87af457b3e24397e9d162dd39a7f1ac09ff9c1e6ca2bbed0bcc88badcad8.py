import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    bias = tl.load(b_ptr + rn)
    acc += bias[None, :]
    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _bitonic_merge_chunk(a, base, width, stride, size, asc):
    # Merge a single bitonic half-window of length `size` (power of two).
    # i in [base, base+size), j = i + size.  All within one stride window.
    offs = base + tl.arange(0, size)
    xa = tl.load(a + offs)
    xj = tl.load(a + offs + size)
    xlo = tl.minimum(xa, xj)
    xhi = tl.maximum(xa, xj)
    cmp = (offs & (stride - 1)) < size
    xlo = tl.where(cmp, xlo, xhi)
    xhi = tl.where(cmp, xhi, xlo)
    xlo = tl.where(asc, xlo, xhi)
    xhi = tl.where(asc, xhi, xlo)
    tl.store(a + offs, xlo)
    tl.store(a + offs + size, xhi)


@triton.jit
def _sort_kernel(x_ptr, n_elem, CHUNK: tl.constexpr):
    # Bitonic sort of the whole 1D buffer (length n_elem, a power of two) in place.
    # Loops over the full width in chunks of CHUNK so register usage stays bounded.
    n = n_elem
    size = n
    while size > 1:
        half = size // 2
        stride = size * 2
        w = 0
        while w < n:
            _bitonic_merge_chunk(x_ptr, w, w + half, stride, half, True)
            w += half
        size = size // 2
    # Final ascending pass (size == 1)
    w = 0
    while w < n:
        _bitonic_merge_chunk(x_ptr, w, w + 1, 2, 1, True)
        w += 1


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        B = x.shape[0]
        N = self.linear.weight.shape[0]
        K = self.linear.weight.shape[1]
        M = B * N

        lin = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_kernel[grid](
            x, self.linear.weight, self.linear.bias, lin,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        tanh_out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_T = 256
        grid_t = (triton.cdiv(M, BLOCK_T),)
        _tanh_kernel[grid_t](tanh_out, tanh_out, M, BLOCK=BLOCK_T)

        # Next power of two >= M, at least 16.
        NPOW = 1
        while NPOW < M:
            NPOW *= 2
        if NPOW < 16:
            NPOW = 16
        buf = torch.empty((NPOW,), dtype=x.dtype, device=x.device)
        buf[:M].copy_(tanh_out.view(-1))
        buf[M:].zero_()
        _sort_kernel[(1,)](buf, NPOW, CHUNK=128)
        return buf[:M]

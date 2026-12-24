import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Tiled GEMM computing y[m, n] = tanh( sum_k x[m, k] * w[n, k] + b[n] ).
    # The outer product over the reduction axis K is accumulated explicitly so
    # every operand and the loop-carried accumulator share the same 2-D shape
    # (no cross-axis None broadcasting, which Triton would promote to 3-D).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(x_ptr + offs_m[:, None] * K + (k0 + offs_k)[None, :])
        b = tl.load(w_ptr + offs_n[None, :] * K + (k0 + offs_k)[:, None])
        a = a.to(tl.float32)
        b = b.to(tl.float32)
        for kk in tl.static_range(BLOCK_K):
            acc += a[:, kk][:, None] * b[kk, :][None, :]

    bvals = tl.load(b_ptr + offs_n).to(tl.float32)
    acc += bvals[None, :]
    acc = tl.math.tanh(acc)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _row_sort_kernel(
    inp_ptr, out_ptr,
    N, LOG2N,
    BLOCK: tl.constexpr,
):
    # One program sorts one row of length N (== BLOCK, a power of two) in
    # ascending order using an in-register L-stage bitonic network.  The whole
    # row lives in a single register vector and the butterfly exchange is done
    # with tl.gather, so no value is ever read back from global memory between
    # stages (reading a stale partner there is what corrupts the sort).
    # tl.minimum / tl.maximum are exact for floats, so the ordering is correct.
    # LOG2N = log2(N) is passed as a runtime value so the network depth adapts
    # to the row length instead of being hard-coded.
    pid = tl.program_id(0)
    base = inp_ptr + pid * N
    offs = tl.arange(0, BLOCK)

    a = tl.load(base + offs)

    for s in range(1, LOG2N + 1):
        for j in range(s - 1, -1, -1):
            partner = offs ^ (1 << j)
            b = tl.gather(a, partner, 0)
            # comparator direction for the final ascending merge
            up = (((offs >> s) ^ (offs >> j)) & 1) == 0
            lo = tl.minimum(a, b)
            hi = tl.maximum(a, b)
            a = tl.where(up, lo, hi)

    tl.store(out_ptr + pid * N + offs, a)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self._params = None

    def _get_params(self, device):
        if self._params is None:
            with torch.no_grad():
                w = torch.empty((self.out_features, self.in_features),
                                dtype=torch.float32, device=device)
                b = torch.empty((self.out_features,), dtype=torch.float32, device=device)
                bound = 1.0 / (self.in_features ** 0.5)
                w.uniform_(-bound, bound)
                b.uniform_(-bound, bound)
            self._params = (w, b)
        return self._params

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        w, b = self._get_params(x.device)
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_tanh_kernel[grid](x, w, b, y, M, N, K,
                                  BLOCK_M, BLOCK_N, BLOCK_K)

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        log2n = N.bit_length() - 1
        _row_sort_kernel[(M,)](y, out, N, log2n, BLOCK=N)
        return out

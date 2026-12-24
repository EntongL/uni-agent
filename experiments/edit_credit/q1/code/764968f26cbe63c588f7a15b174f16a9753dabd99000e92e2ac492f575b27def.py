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
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bvals = tl.load(b_ptr + offs_n)
    acc = acc + bvals[None, :]
    acc = tl.math.tanh(acc)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _f2k(x):
    # order-preserving 32-bit key for a float32 tensor (ascending)
    xb = x.to(tl.int32, bitcast=True)
    return tl.where(xb < 0, ~xb, xb | 0x80000000)


@triton.jit
def _k2f(k):
    val = tl.where(k >= 2147483648, k & 0x7FFFFFFF, ~k)
    return val.to(tl.float32, bitcast=True)


@triton.jit
def _row_sort_kernel(
    inp_ptr, out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # one program sorts one row of length N == BLOCK in ascending order.
    # N is a power of two and BLOCK == 2^L; run an L-stage bitonic network.
    offs = tl.arange(0, BLOCK)
    base = inp_ptr + tl.program_id(0) * N

    x = tl.load(base + offs)
    key = _f2k(x)

    for s in tl.static_range(1, 10):
        step = 1 << s
        for j in tl.static_range(s - 1, -1, -1):
            half = 1 << j
            partner = offs ^ half
            other = tl.load(base + partner)
            okey = _f2k(other)
            up = ((offs >> (s - 1)) & 1) == 0
            take = (up) == (key < okey)
            key = tl.where(take, tl.minimum(key, okey), tl.maximum(key, okey))

    out = _k2f(key)
    tl.store(out_ptr + tl.program_id(0) * N + offs, out)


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

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_tanh_kernel[grid](x, w, b, y, M, N, K,
                                  BLOCK_M, BLOCK_N, BLOCK_K)

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        _row_sort_kernel[(M,)](y, out, N, BLOCK=N)
        return out

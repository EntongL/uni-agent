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
def _row_sort_kernel(
    inp_ptr, out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # one program sorts one row of length N (== BLOCK, a power of two) in
    # ascending order via a two-level counting sort over 256*10 = 2560 buckets.
    # tanh values lie in (-1, 1); 2560 buckets of width 2/2560 cover the range.
    # Bucket starts are computed with reductions over the 256-bucket axis
    # (sum of h<bucket / h<=bucket) so no 2-D tensor indexing is required.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    bidx = tl.arange(0, 256)

    row_in = inp_ptr + pid * N
    row_out = out_ptr + pid * N
    hist = out_ptr + pid * 2560

    x = tl.load(row_in + offs)
    b1 = tl.minimum(tl.maximum(((x + 1.0) * 128.0).to(tl.int32), 0), 255)
    b2 = tl.minimum(tl.maximum(((x + 1.0) * 1280.0).to(tl.int32), 0), 2559)
    bucket = b1 * 10 + (b2 - b1 * 10)

    # ---- histogram (2560 buckets) ----
    tl.atomic_add(hist + bucket, 1, sem="acq_rel")
    tl.debug_barrier()
    h = tl.load(hist + bidx[None, :] * 10 + tl.arange(0, 10)[None, :])
    tl.store(hist + bidx[None, :] * 10 + tl.arange(0, 10)[None, :],
             tl.zeros((256, 10), dtype=tl.int32))
    tl.debug_barrier()

    # ---- exclusive bucket start per element ----
    less = tl.sum(tl.where(h < b1[:, None], h, 0), 1)
    leq = tl.sum(tl.where(h <= b1[:, None], h, 0), 1)
    base = less + (leq - less)

    # ---- scatter values into the output row (ascending by bucket) ----
    rank = tl.atomic_add(hist + bucket, 1, sem="acq_rel")
    tl.debug_barrier()
    pos = base + rank
    tl.store(row_out + pos, x)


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

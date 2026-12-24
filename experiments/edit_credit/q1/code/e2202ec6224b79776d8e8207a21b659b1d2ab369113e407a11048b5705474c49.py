import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(X, W, B, OUT,
                        M, N, K,
                        BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    # OUT[m, n] = tanh( sum_k X[m, k] * W[n, k] + B[n] )
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.math.tanh(acc)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sort_kernel(V, OUT, total,
                 NPROG: tl.constexpr,
                 BLOCK: tl.constexpr):
    # Each program owns a contiguous chunk of V.  It sorts its chunk with a
    # register-based selection sort, then iteratively merges every program's
    # (already sorted) chunk into a running 2-D register array so that the
    # global ascending order is preserved.  Merging my own chunk into the
    # accumulator is a no-op, so every program id is safe to include.
    pid = tl.program_id(0)
    chunk = tl.cdiv(total, NPROG)
    start = pid * chunk
    end = tl.minimum(start + chunk, total)

    idx = tl.arange(0, BLOCK)
    inf = float('inf')

    # Load my own chunk (masked tail -> inf so it sinks to the back).
    myi = start + idx
    x = tl.load(V + myi, mask=myi < end, other=inf)

    # Selection-sort my chunk in ascending order (keep A as a 2-D row).
    A = x[None, :]
    for i in range(0, BLOCK):
        m_i = tl.min(tl.where(idx >= i, A, inf))
        A = tl.where(idx == i, m_i, A)
        A = tl.where(idx == i, inf, A)

    M = A

    # Merge in every program's chunk.
    for j in range(0, NPROG):
        j0 = j * chunk
        j1 = tl.minimum(j0 + chunk, total)
        yi = j0 + idx
        y = tl.load(V + yi, mask=yi < j1, other=inf)

        # Selection-sort the other chunk (keep B as a 2-D row).
        B = y[None, :]
        for i in range(0, BLOCK):
            m_i = tl.min(tl.where(idx >= i, B, inf))
            B = tl.where(idx == i, m_i, B)
            B = tl.where(idx == i, inf, B)

        # Stable 2-way merge of sorted A (row 0) and B (row 1) into M.
        # Element i is min of A[i:], B[i:] over the remaining positions.
        for i in range(0, BLOCK):
            a_min = tl.min(tl.where(idx >= i, A, inf))
            b_min = tl.min(tl.where(idx >= i, B, inf))
            take_a = a_min <= b_min
            m_i = tl.where(take_a, a_min, b_min)
            A = tl.where(idx == i, inf, A)
            B = tl.where(idx == i, inf, B)
            M = tl.where(idx == i, m_i, M)

        A = M

    # Write back only the valid elements of my chunk.
    tl.store(OUT + myi, tl.reshape(M, (BLOCK,)), mask=myi < end)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Same parameter semantics as nn.Linear: weight [out,in], bias [out].
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        dtype = x.dtype
        total = M * N

        t = torch.empty((total,), dtype=dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_tanh_kernel[grid](x, self.weight, self.bias, t, M, N, K,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        out = torch.empty((total,), dtype=dtype, device=x.device)
        NPROG = 8
        BLOCK = 2048
        _sort_kernel[(NPROG,)](t, out, total, NPROG=NPROG, BLOCK=BLOCK)
        return out

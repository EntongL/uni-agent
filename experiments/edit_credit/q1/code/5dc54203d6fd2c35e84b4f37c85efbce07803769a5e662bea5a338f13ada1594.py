import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = tanh( sum_k x[m, k] * w[n, k] + b[n] )
    # w is stored as nn.Linear weight, shape [N, K]; bias folded inside the K loop so
    # masked tail columns (k>=K) contribute exactly 0, avoiding garbage in masked N cols.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    b = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(0, tl.cdiv(K, BK)):
        kmask = (offs_k + i * BK) < K
        xk = tl.load(x_ptrs, mask=m_mask[:, None] & kmask[None, :], other=0.0)
        wk = tl.load(w_ptrs, mask=n_mask[:, None] & kmask[None, :], other=0.0)
        wk = tl.where(kmask[None, :], wk, b[:, None])
        acc += tl.dot(xk, tl.trans(wk))
        x_ptrs += BK
        w_ptrs += BK

    # tanh(x) = 1 - 2 / (exp(2x) + 1), stable for x < 0; symmetric form for x >= 0
    t = tl.exp(2.0 * acc)
    y = tl.where(acc >= 0.0, 1.0 - 2.0 / (t + 1.0), 2.0 / (1.0 / t + 1.0) - 1.0)
    y = y.to(out_ptr.dtype.element_ty)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _select_sorted_kernel(a_ptr, b_ptr, o_ptr,
                          W: tl.constexpr, K: tl.constexpr):
    # o = the smallest K elements of the multiset {a, b}, ascending.
    # a (len W) is the lower half, b (len W) the upper half. W = 2K.
    offs = tl.arange(0, W)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    for _ in range(0, K):
        m_a = tl.min(a, axis=0)
        m_b = tl.min(b, axis=0)
        take_a = m_a <= m_b
        val = tl.where(take_a, m_a, m_b)
        tl.store(o_ptr + _, val)
        a = tl.where(offs == tl.argmin(a, axis=0), float('inf'), a)
        b = tl.where(offs == tl.argmin(b, axis=0), float('inf'), b)


@triton.jit
def _merge_two_kernel(a_ptr, b_ptr, o_ptr,
                      W: tl.constexpr, K: tl.constexpr):
    # o = merge of two ascending runs of length W (a then b), ascending.
    # Loads exactly K elements total: first K of a, first K of b.
    offs = tl.arange(0, K)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + K + offs)
    for _ in range(0, K):
        m_a = tl.min(a, axis=0)
        m_b = tl.min(b, axis=0)
        take_a = m_a <= m_b
        val = tl.where(take_a, m_a, m_b)
        tl.store(o_ptr + _, val)
        a = tl.where(offs == tl.argmin(a, axis=0), float('inf'), a)
        b = tl.where(offs == tl.argmin(b, axis=0), float('inf'), b)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x2d = x.reshape(-1, self.in_features)
        M, K = x2d.shape
        N = self.out_features
        w = self.linear.weight
        b = self.linear.bias

        # Copy weight into a contiguous [N, K] tensor for stable pointer indexing.
        w2d = w.reshape(N, K).contiguous()

        out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
        BM = min(128, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x2d, w2d, b, out, M, N, K, BM=BM, BN=BN, BK=BK)

        total = M * N  # 16384
        W = 512        # per-program tile width (fits in UB)
        P = total // W  # 32 sorted tiles

        # Stage buffers (one level each, reused by reordering pointers each level).
        t0 = out.reshape(-1)
        t1 = torch.empty((P * W,), dtype=out.dtype, device=x2d.device)
        t2 = torch.empty((P * W,), dtype=out.dtype, device=x2d.device)

        # Level 1: 32 programs -> 16 sorted tiles of width 512 (select from two 512 tiles).
        for i in range(P // 2):
            _select_sorted_kernel[(1,)](t0 + (2 * i) * W, t0 + (2 * i + 1) * W,
                                        t1 + i * W, W=W, K=W // 2)
        # Level 2: 16 programs -> 8 sorted tiles.
        for i in range(P // 4):
            _merge_two_kernel[(1,)](t1 + (2 * i) * W, t1 + (2 * i + 1) * W,
                                    t2 + i * W, W=W, K=W // 2)
        # Level 3: 8 programs -> 4 sorted tiles.
        for i in range(P // 8):
            _merge_two_kernel[(1,)](t2 + (2 * i) * W, t2 + (2 * i + 1) * W,
                                    t1 + i * W, W=W, K=W // 2)
        # Level 4: 4 programs -> 2 sorted tiles.
        for i in range(P // 16):
            _merge_two_kernel[(1,)](t1 + (2 * i) * W, t1 + (2 * i + 1) * W,
                                    t2 + i * W, W=W, K=W // 2)
        # Level 5: 1 program -> fully sorted output of width 1024 (2 tiles of 512).
        _merge_two_kernel[(1,)](t2, t2 + W, t1, W=W, K=W // 2)

        return t1[:total]

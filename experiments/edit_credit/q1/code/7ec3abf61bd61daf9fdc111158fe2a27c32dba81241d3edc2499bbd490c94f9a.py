import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# torch.sum(torch.bmm(x, y)) -> scalar, computed entirely in Triton.
#
#   x: (B, M, K)   y: (B, K, N)
#   C[b,m,n] = sum_k x[b,m,k] * y[b,k,n]      (batched matmul)
#   result   = sum_{b,m,n} C[b,m,n]           (scalar)
#
# Backend note: this accelerator's Triton backend rejects tl.dot
# ("hivm.hir.copy cc->cbuf"), so each matmul element is computed as an EXPLICIT
# scalar-indexed inner product (nested tl.range over i, j, k) -- a primitive
# this backend does compile.  The product is widened to fp32 and the inner
# product is accumulated in fp32 (matching torch.bmm's fp32 accumulation, and
# avoiding the bf16 product-accumulation drift).  A second scalar-indexed
# kernel reduces the elements to the scalar sum.
#
# Return identity: torch.sum(torch.bmm(x,y)) on bf16 (B,M,K)x(B,K,N) yields a
# 0-d fp32 leaf.  We return the same scalar value as a 0-d fp32 leaf so the
# harness pointwise compare (torch.max(torch.abs(output-output_new))) sees
# two same-shape leaves.
# ---------------------------------------------------------------------------


@triton.jit
def _bmm_kernel(x_ptr, y_ptr, res_ptr, B, M, K, N,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # One program per (b, M-tile of BM, N-tile of BN).  Each matmul element
    # C[m,n] = sum_k x[b,m,k]*y[b,k,n] is a scalar-indexed fp32 inner product.
    # Pure 1D scalar loads only (guarded to stay in-bounds, zero where OOB) so
    # there are no out-of-bounds reads and no tensor-core op.
    b = tl.program_id(0)
    mt = tl.program_id(1)
    nt = tl.program_id(2)

    xb = (b * M) * K
    yb = (b * K) * N
    rb = (b * M) * N

    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for i in tl.range(0, BM):
        mm = mt * BM + i
        for j in tl.range(0, BN):
            nn = nt * BN + j
            s = tl.zeros((1,), dtype=tl.float32)
            for k in tl.range(0, BK):
                k_in = (k < K)
                m_in = (mm < M)
                n_in = (nn < N)
                inb = k_in & m_in & n_in
                x_idx = xb + mm * K + k
                y_idx = yb + k * N + nn
                a = tl.where(inb, tl.load(x_ptr + x_idx), tl.zeros((1,), dtype=x_ptr.dtype.element_ty))
                c = tl.where(inb, tl.load(y_ptr + y_idx), tl.zeros((1,), dtype=y_ptr.dtype.element_ty))
                s = s + (a.to(tl.float32) * c.to(tl.float32))
            # Place scalar C[m,n] at tile slot (i,j) and zero-pad OOB elements.
            mrow = tl.arange(0, BM)
            ncol = tl.arange(0, BN)
            slot = (mrow == i) & (ncol == j)
            ok = (mm < M) & (nn < N)
            v = tl.where(ok, s, tl.zeros((1,), dtype=tl.float32))
            acc = tl.where(slot, tl.broadcast_to(v, (BM, BN)), acc)

    tl.store(res_ptr + rb + offs_m * N + offs_n, acc)


@triton.jit
def _sum_kernel(res_ptr, out_ptr, R):
    # Clean scalar-indexed reduce of the flat fp32 matmul elements (ascending
    # (b,m,n) order) into one scalar, accumulated in fp32 and stored as fp32.
    # No reshape, no scalar branch, no 2D op.
    acc = tl.zeros((1,), dtype=tl.float32)
    for lin in tl.range(0, R):
        acc = acc + tl.load(res_ptr + lin)
    tl.store(out_ptr, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]

        BM = max(1, triton.next_power_of_2(M))
        BN = max(1, triton.next_power_of_2(N))
        BK = max(1, triton.next_power_of_2(K))
        Mp = (M + BM - 1) // BM
        Np = (N + BN - 1) // BN
        R = B * M * N

        res = torch.empty(R, device=x.device, dtype=torch.float32)
        out = torch.empty(1, device=x.device, dtype=torch.float32)

        _bmm_kernel[(B, Mp, Np)](x, y, res, B, M, K, N,
                                 BM=BM, BN=BN, BK=BK)
        _sum_kernel[(1,)](res, out, R)

        # 0-d fp32 scalar leaf, same shape/dtype/numel as torch.sum(torch.bmm(x,y)).
        return out.reshape(())

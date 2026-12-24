import torch
import triton
import triton.language as tl


@triton.jit
def _fused_all_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                      M, N1, N2, K,
                      BM: tl.constexpr, BN1: tl.constexpr, BK: tl.constexpr):
    # Single kernel: compute h2 = Linear2(Linear1(eq(x,x)))  (M, N2)
    # then out = h2 @ h2.t()  (M, M)
    # M is small (64); a single program computes the whole thing.
    offs_m = tl.arange(0, BM)
    mask_m = offs_m < M

    # ---- compute full h2 (BM, N2) ----
    # h1[m, n1] = sum_k eq(x)[m,k] * w1[n1,k] + b1[n1]
    # h2[m, n2] = sum_n1 h1[m,n1] * w2[n2,n1] + b2[n2]
    # We compute h2 by iterating over n1 in tiles of BN1.
    # For each n1 tile, compute h1 tile (BM, BN1), then accumulate into h2.
    # h2 needs all n2, so we keep h2 as (BM, N2) accumulator.
    h2 = tl.zeros((BM, N2), dtype=tl.float32)
    for n1_start in range(0, N1, BN1):
        offs_n1 = n1_start + tl.arange(0, BN1)
        mask_n1 = offs_n1 < N1
        h1 = tl.zeros((BM, BN1), dtype=tl.float32)
        for k in range(0, K, BK):
            offs_k = k + tl.arange(0, BK)
            mask_k = offs_k < K
            x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            a = tl.where(x == x, 1.0, 0.0)
            w1t = tl.load(w1_ptr + offs_n1[None, :] * K + offs_k[:, None],
                          mask=mask_n1[None, :] & mask_k[:, None], other=0.0)
            h1 += tl.dot(a, w1t)
        b1 = tl.load(b1_ptr + offs_n1, mask=mask_n1, other=0.0)
        h1 += b1[None, :]
        # w2 tile (BN1, N2): w2[n1, n2] = w2_ptr[n2 * N1 + n1]
        offs_n2 = tl.arange(0, N2)
        w2t = tl.load(w2_ptr + offs_n1[:, None] + offs_n2[None, :] * N1,
                      mask=mask_n1[:, None], other=0.0)
        h2 += tl.dot(h1, w2t)
    b2 = tl.load(b2_ptr + tl.arange(0, N2))
    h2 += b2[None, :]

    # ---- out = h2 @ h2.t()  (BM, BM) ----
    # out[m, n] = sum_n2 h2[m, n2] * h2[n, n2]
    acc = tl.dot(h2, tl.trans(h2))
    tl.store(out_ptr + offs_m[:, None] * M + offs_m[None, :], acc,
             mask=mask_m[:, None] & mask_m[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = torch.nn.Linear(input_dim, dim1)
        self.dim2 = torch.nn.Linear(dim1, dim2)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape

        w1 = self.dim1.weight
        b1 = self.dim1.bias
        N1 = w1.shape[0]
        w2 = self.dim2.weight
        b2 = self.dim2.bias
        N2 = w2.shape[0]

        out = torch.empty((M, M), dtype=torch.float32, device=x.device)
        BM = 64
        BN1 = 32
        BK = 32
        grid = (1,)
        _fused_all_kernel[grid](x, w1, b1, w2, b2, out,
                                M, N1, N2, K,
                                BM=BM, BN1=BN1, BK=BK)
        return out

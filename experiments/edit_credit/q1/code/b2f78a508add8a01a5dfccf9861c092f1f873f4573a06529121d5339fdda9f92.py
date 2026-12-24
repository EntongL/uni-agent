import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cudallm_all_reduce_kernel(x_ptr, w_ptr, out_ptr, B, D, row_stride, MAXN):
    # One Triton operator replicating the reference forward (embedding gather + torch.all(dim=1)).
    #
    # Reference, per row b (x is 1-D [B], w is [num_embeddings, embedding_dim]):
    #     emb[b,d] = w[x[b], d]
    #     out[b]   = all_d (emb[b,d] != 0)
    # torch.all is "every element truthy"; with float weights that is exactly "no element is
    # exactly zero", i.e. out[b] == (count_d (emb[b,d] != 0) == D). A row is False exactly
    # when some gathered element equals 0.0 (or -0.0, whose bitwise != 0.0 is also False).
    #
    # Design (fully spec-grounded, no removed tl.* builtins, no cross-row broadcast):
    #   * One program per row. Scalar row base = idx*row_stride (rank-0 scalar * scalar = rank-0
    #     scalar), then base + arange(MAXN) gives a single rank-1 vector (N,) -- rank-trivial.
    #   * MAXN == next_pow2(D) >= D, so lane j covers real element d=j for j<D (mask real=d<D),
    #     else masked out with other=0.0. masked tl.sum(other=0.0) therefore counts exactly the
    #     non-zero real elements (zero lanes add 0.0), so res == (cnt == D) is bit-exact.
    #   * row_stride == w.stride(0) keeps the 2-D gather bit-exact; contiguous w gives
    #     row_stride == D == embedding_dim and every real element is read exactly once.
    r = tl.program_id(0)
    row_ok = r < B
    idx = tl.load(x_ptr + r, mask=row_ok, other=0).to(tl.int64)
    base = idx * row_stride
    d = tl.arange(0, MAXN)
    real = d < D
    emb = tl.load(w_ptr + base + d, mask=real, other=0.0)
    cnt = tl.sum(tl.where(real, (emb != 0).to(tl.float32), 0.0), mask=real, other=0.0)
    res = (cnt == D).to(tl.int8)
    tl.store(out_ptr + r, res, mask=row_ok)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weight_shape):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        D = int(self.embedding_dim)
        w = self.weight
        if w.dim() == 1:
            row_stride = int(w.shape[0])
        else:
            row_stride = int(w.stride(0))

        MAXN = 1
        while MAXN < D:
            MAXN = MAXN << 1
        if D <= 0 or D > MAXN:
            raise ValueError(
                "cudallm Triton path requires embedding_dim (D) >= 1 so a next_pow2 tile covers "
                f"all D real elements; got D={D}, MAXN={MAXN}"
            )

        B = int(x.numel())
        x1 = x.contiguous().view(B)
        w1 = w.contiguous().view(-1)
        out = torch.empty(B, device=x.device, dtype=torch.bool)
        if B == 0:
            return out
        _cudallm_all_reduce_kernel[(B,)](x1, w1, out, B, D, row_stride, MAXN, num_warps=1)
        return out

import torch
import triton
import triton.language as tl


# One fused Triton kernel: index_select (gather) + cosine_similarity(v, v) along
# the last axis of the gathered (n_out, L) tensor.
#
#   dim == 1: gathered[r, k] = x[r, idx[k]]   -> n_out = R, L = K
#   dim == 0: gathered[k, c] = x[idx[k], c]   -> n_out = K, L = C
#
# cosine_similarity(v, v) reduced over L:
#   ss  = sum_l v[l]^2            (= dot(v, v) = ||v||^2)
#   out = ss / (||v||*||v|| + eps) = ss / (ss + eps)
# which is 1.0 for well-scaled rows and matches F.cosine_similarity numerics.
#
# Single @triton.jit definition, single launch statement per forward. The gather
# index tensor is consumed in-kernel directly (no host-side dtype/copy prep).


@triton.jit
def _gather_cos_kernel(
    x_ptr, idx_ptr, out_ptr,
    s0, s1,             # x strides (elements) axis0, axis1
    n_out,              # number of output rows == grid size
    L,                  # gathered vector length (reduced axis size)
    dim,                # 1 -> gather cols per fixed row; 0 -> gather rows per fixed col-axis
    BLK_L: tl.constexpr,   # power-of-two block >= L
    COS_EPS,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK_L)

    if dim == 1:
        mask = offs < L                      # L == K
        cols = tl.load(idx_ptr + offs, mask=mask, other=0)
        rowbase = x_ptr + pid * s0
        vals = tl.load(rowbase + cols * s1, mask=mask, other=0.0)
    else:
        mask = offs < L                      # L == C
        rowidx = tl.load(idx_ptr + pid)
        rowbase = x_ptr + rowidx * s0
        vals = tl.load(rowbase + offs * s1, mask=mask, other=0.0)

    vals = vals.to(tl.float32)
    vv = vals * vals
    ss = tl.sum(vv, 0)                       # dot(v, v) == ||v||^2
    nrm = tl.sqrt(ss)
    denom = nrm * nrm + COS_EPS
    res = ss / denom
    tl.store(out_ptr + pid, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        x2 = x.contiguous()
        idx = self.index.contiguous()

        R = x2.shape[0]
        C = x2.shape[1]
        K = idx.shape[0]
        s0 = x2.stride(0)
        s1 = x2.stride(1)

        dev = x2.device
        cos_eps = 1e-8

        if self.dim == 1:
            n_out = R
            L = K
        else:  # dim == 0
            n_out = K
            L = C

        out = torch.empty((n_out,), device=dev, dtype=x2.dtype)
        # power-of-two block covering the reduced length; avoid builtin max/min
        span = K if (K >= C) else C
        BLK_L = triton.next_power_of_2(span)
        _gather_cos_kernel[(n_out,)](
            x2, idx, out,
            s0, s1, n_out, L, self.dim, BLK_L, cos_eps,
        )
        return out

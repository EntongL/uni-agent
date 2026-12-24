import torch
import triton
import triton.language as tl


# Each program handles one output row i. The reduced (cosine) dimension is dim=1
# of the index_select output. We gather the selected vector for that row, then
# compute cosine_similarity(v, v) = dot(v,v) / (||v||*||v|| + eps).
#
# Layouts handled (2D x, contiguous or strided):
#   dim == 1: out[r, k] = x[r, idx[k]]            -> n_out = R, vec len L = K
#   dim == 0: out[k, c] = x[idx[k], c]            -> n_out = K, vec len L = C
# Cosine is always reduced over the last axis of the (n_out, L) gathered tensor.
#
# Single Triton kernel launch per forward; index tensor is consumed in-kernel
# directly (no host-side dtype/copy prep kernels).


@triton.jit
def _cos_dim1_kernel(
    x_ptr, idx_ptr, out_ptr,
    s0, s1,           # x strides (elements) for axis0 (rows), axis1 (cols)
    K,                # number of selected indices == gathered vector length L
    BLK_L: tl.constexpr,   # power-of-two block covering L
    COS_EPS,
):
    pid = tl.program_id(0)          # output row r in [0, R)
    base = x_ptr + pid * s0         # pointer to row r, col 0
    offs = tl.arange(0, BLK_L)
    mask = offs < K
    cols = tl.load(idx_ptr + offs, mask=mask, other=0)
    vals = tl.load(base + cols * s1, mask=mask, other=0.0)
    vals = vals.to(tl.float32)
    vv = vals * vals
    ss = tl.sum(vv, 0)              # dot(v, v) == ||v||^2
    nrm = tl.sqrt(ss)
    denom = nrm * nrm + COS_EPS
    res = ss / denom
    tl.store(out_ptr + pid, res)


@triton.jit
def _cos_dim0_kernel(
    x_ptr, idx_ptr, out_ptr,
    s0, s1,           # x strides (elements)
    C,                # x axis1 size == gathered vector length L
    BLK_L: tl.constexpr,
    COS_EPS,
):
    pid = tl.program_id(0)          # output row k in [0, K)
    rowidx = tl.load(idx_ptr + pid)
    base = x_ptr + rowidx * s0      # pointer to selected row, col 0
    offs = tl.arange(0, BLK_L)
    mask = offs < C
    vals = tl.load(base + offs * s1, mask=mask, other=0.0)
    vals = vals.to(tl.float32)
    vv = vals * vals
    ss = tl.sum(vv, 0)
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
            out = torch.empty((n_out,), device=dev, dtype=x2.dtype)
            BLK_L = triton.next_power_of_2(L)
            _cos_dim1_kernel[(n_out,)](
                x2, idx, out,
                s0, s1, K, BLK_L, cos_eps,
            )
        else:  # dim == 0
            n_out = K
            L = C
            out = torch.empty((n_out,), device=dev, dtype=x2.dtype)
            BLK_L = triton.next_power_of_2(L)
            _cos_dim0_kernel[(n_out,)](
                x2, idx, out,
                s0, s1, C, BLK_L, cos_eps,
            )
        return out

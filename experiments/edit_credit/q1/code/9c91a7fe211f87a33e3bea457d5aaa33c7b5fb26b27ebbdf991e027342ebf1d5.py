import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_self_sel_kernel(
    X_ptr,        # input tensor (R, C), row-major strides passed explicitly
    IDX_ptr,      # index tensor (L,) int
    OUT_ptr,      # output tensor
    R,            # size of dim0
    C,            # size of dim1
    L,            # number of selected indices
    s0,           # stride of x along dim0
    s1,           # stride of x along dim1
    SEL_DIM: tl.constexpr,   # 1 -> select columns, reduce per row (out len R)
                             # 0 -> select rows,     reduce per col (out len C)
    BLOCK_L: tl.constexpr,
):
    offs_l = tl.arange(0, BLOCK_L)
    lm = offs_l < L
    sel = tl.load(IDX_ptr + offs_l, mask=lm, other=0)

    if SEL_DIM == 1:
        pid = tl.program_id(0)          # row index
        # value vector: x[pid, sel[j]]  reduced over j -> out[pid]
        base = X_ptr + pid * s0
        ptrs = base + sel.to(tl.int64) * s1
        v = tl.load(ptrs, mask=lm, other=0.0)
        sq = tl.sum(v * v, axis=0)
        out_off = pid
    else:
        pid = tl.program_id(0)          # col index
        # value vector: x[sel[j], pid]  reduced over j -> out[pid]
        base = X_ptr + pid * s1
        ptrs = base + sel.to(tl.int64) * s0
        v = tl.load(ptrs, mask=lm, other=0.0)
        sq = tl.sum(v * v, axis=0)
        out_off = pid

    # cosine_similarity(v, v) = dot(v,v) / (norm(v)*norm(v)); norm(v)^2 = sq,
    # so norm(v)*norm(v) = sq. PyTorch adds eps=1e-8 to the denominator path via
    # normalize; reproduce the self-similarity ratio with that eps floor.
    eps = 1e-8
    res = sq / (sq + eps)
    tl.store(OUT_ptr + out_off, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.dim = dim
        self.index = index.detach()

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        L = self.index.shape[0]
        idx = self.index.to(x.device)

        sel_dim = 1 if self.dim == 1 else 0
        out_len = R if sel_dim == 1 else C
        out = torch.empty(out_len, device=x.device, dtype=x.dtype)

        BLOCK_L = triton.next_power_of_2(L)
        grid = (out_len,)
        _cosine_self_sel_kernel[grid](
            x, idx, out,
            R, C, L,
            x.stride(0), x.stride(1),
            SEL_DIM=sel_dim,
            BLOCK_L=BLOCK_L,
        )
        return out

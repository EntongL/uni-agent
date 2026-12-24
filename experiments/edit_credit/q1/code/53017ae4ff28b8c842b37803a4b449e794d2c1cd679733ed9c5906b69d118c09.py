import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_keepdim_softmax_fused(X, OUT, M, N,
                                REDUCE_DIM: tl.constexpr,
                                BLOCK_RE: tl.constexpr):
    # Single fused kernel reproducing the reference exactly:
    #   amax = torch.amax(x, dim=REDUCE_DIM, keepdim=True)
    #   out  = torch.softmax(amax, dim=REDUCE_DIM)
    # After keepdim the reduced axis has extent 1, so the subsequent softmax runs
    # over a size-1 axis. One program handles one output line (a column when
    # REDUCE_DIM==0, a row when REDUCE_DIM==1); it reduces the amax over the full
    # original reduction axis, then applies the size-1-axis softmax to the kept
    # element using real max/exp/sum/div primitives, and stores the single value.
    pid = tl.program_id(0)
    if REDUCE_DIM == 0:
        # line = column j=pid ; reduction axis is rows i in [0, M)
        re_i = tl.arange(0, BLOCK_RE)
        remask = re_i < M
        xline = tl.load(X + re_i * N + pid, mask=remask, other=float('-inf'))
        amax_line = tl.max(xline, 0)
        kept = tl.full((1,), amax_line, dtype=X.dtype.element_ty)
        smax = tl.max(kept, 0)
        ee = tl.exp(kept - smax)
        ssum = tl.sum(ee, 0)
        val = tl.sum(ee / ssum, 0)
        tl.store(OUT + pid, val)
    else:
        # line = row i=pid ; reduction axis is cols j in [0, N)
        re_i = tl.arange(0, BLOCK_RE)
        remask = re_i < N
        xline = tl.load(X + pid * N + re_i, mask=remask, other=float('-inf'))
        amax_line = tl.max(xline, 0)
        kept = tl.full((1,), amax_line, dtype=X.dtype.element_ty)
        smax = tl.max(kept, 0)
        ee = tl.exp(kept - smax)
        ssum = tl.sum(ee, 0)
        val = tl.sum(ee / ssum, 0)
        tl.store(OUT + pid, val)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = int(self.dim)
        M, N = x.shape
        dev = x.device
        rd = 0 if dim == 0 else 1
        line_count = N if rd == 0 else M
        red_extent = M if rd == 0 else N
        out_shape = (1, N) if rd == 0 else (M, 1)
        out = torch.empty(out_shape, device=dev, dtype=x.dtype)
        _amax_keepdim_softmax_fused[(line_count,)](
            x, out, M, N,
            REDUCE_DIM=rd,
            BLOCK_RE=triton.next_power_of_2(red_extent))
        return out

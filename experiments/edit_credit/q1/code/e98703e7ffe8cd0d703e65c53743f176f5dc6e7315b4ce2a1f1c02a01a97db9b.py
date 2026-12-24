import torch
import torch.nn
import triton
import triton.language as tl


@triton.jit
def _cos_self_kernel(x_ptr, idx_ptr, out_ptr, N, M, K, eps,
                     DIM: tl.constexpr, BLOCK_IN: tl.constexpr):
    r = tl.program_id(0)
    if DIM == 1:
        offs = tl.arange(0, BLOCK_IN)
        mask = offs < M
        cols = tl.load(idx_ptr + offs, mask=mask, other=0)
        vals = tl.load(x_ptr + r * K + cols, mask=mask, other=0.0)
        sq = vals * vals
        ss = tl.sum(tl.where(mask, sq, 0.0), 0)
    else:
        src_row = tl.load(idx_ptr + r)
        offs = tl.arange(0, BLOCK_IN)
        mask = offs < K
        vals = tl.load(x_ptr + src_row * K + offs, mask=mask, other=0.0)
        sq = vals * vals
        ss = tl.sum(tl.where(mask, sq, 0.0), 0)
    norm = tl.sqrt(ss)
    ne = tl.maximum(norm, eps)
    res = ss / (ne * ne)
    tl.store(out_ptr + r, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        idx = self.index
        dim = int(self.dim)
        eps = 1e-8
        x2 = x.contiguous()
        N, K = x2.shape
        M = idx.numel()
        dev = x2.device
        if dim == 1:
            R = N
            IN = M
            out = torch.empty((R,), device=dev, dtype=x2.dtype)
            _cos_self_kernel[(R,)](x2, idx, out, N, M, K, eps, DIM=1,
                                   BLOCK_IN=triton.next_power_of_2(IN))
        else:
            R = M
            IN = K
            out = torch.empty((R,), device=dev, dtype=x2.dtype)
            _cos_self_kernel[(R,)](x2, idx, out, N, M, K, eps, DIM=0,
                                   BLOCK_IN=triton.next_power_of_2(IN))
        return out

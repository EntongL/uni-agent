import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_cos_self_kernel(
    x_ptr,          # *T, 2D row-major (R, C), row stride C
    idx_ptr,        # selected indices, length K
    out_ptr,        # *T, output vector
    R, C, K,
    x_row_stride,
    eps,
    MODE: tl.constexpr,     # 1 -> dim==1 (reduce over K selected cols, out per row)
                            # 0 -> dim==0 (reduce over C cols of selected row, out per k)
    BLOCK_N: tl.constexpr,
):
    o = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    if MODE == 1:
        # out[o] over selected columns of row o ; reduce extent K
        nmask = offs_n < K
        sel = tl.load(idx_ptr + offs_n, mask=nmask, other=0)
        base = x_ptr + o * x_row_stride
        a = tl.load(base + sel, mask=nmask, other=0.0)
        b = tl.load(base + sel, mask=nmask, other=0.0)
        na = tl.maximum(tl.sqrt(tl.sum(a * a, axis=0)), eps)
        nb = tl.maximum(tl.sqrt(tl.sum(b * b, axis=0)), eps)
        res = tl.sum((a / na) * (b / nb), axis=0)
        tl.store(out_ptr + o, res)
    else:
        # out[o] over all C cols of selected row index[o] ; reduce extent C
        nmask = offs_n < C
        src = tl.load(idx_ptr + o)
        base = x_ptr + src * x_row_stride
        a = tl.load(base + offs_n, mask=nmask, other=0.0)
        b = tl.load(base + offs_n, mask=nmask, other=0.0)
        na = tl.maximum(tl.sqrt(tl.sum(a * a, axis=0)), eps)
        nb = tl.maximum(tl.sqrt(tl.sum(b * b, axis=0)), eps)
        res = tl.sum((a / na) * (b / nb), axis=0)
        tl.store(out_ptr + o, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.dim = dim
        idx = index
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(idx)
        self.index = torch.nn.Parameter(idx, requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        index = self.index
        dim = int(self.dim)
        R = int(x.shape[0])
        C = int(x.shape[1])
        K = int(index.shape[0])
        fdt = x.dtype
        eps = 1e-8

        if dim == 1:
            O = R
            N_IN = K
            out = torch.empty((R,), device=x.device, dtype=fdt)
            MODE = 1
        else:
            O = K
            N_IN = C
            out = torch.empty((K,), device=x.device, dtype=fdt)
            MODE = 0

        BLOCK_N = triton.next_power_of_2(N_IN)
        _index_select_cos_self_kernel[(O,)](
            x, index, out, R, C, K, C, eps, MODE=MODE, BLOCK_N=BLOCK_N
        )
        return out

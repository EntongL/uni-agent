import torch
import triton
import triton.language as tl


@triton.jit
def _cos_self_selected_cols_kernel(
    x_ptr,          # *T, 2D row-major (R, C), row stride C
    idx_ptr,        # selected column indices, length K
    out_ptr,        # *T, shape (R,)
    R, C, K,
    x_row_stride,
    eps,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    kmask = offs_k < K
    sel = tl.load(idx_ptr + offs_k, mask=kmask, other=0)
    base = x_ptr + row * x_row_stride
    # two independent gathers of the same selected slice: input1 and input2
    a = tl.load(base + sel, mask=kmask, other=0.0)
    b = tl.load(base + sel, mask=kmask, other=0.0)
    # F.normalize(x, p=2, dim, eps) == x / max(||x||_2, eps)
    na = tl.maximum(tl.sqrt(tl.sum(a * a, axis=0)), eps)
    nb = tl.maximum(tl.sqrt(tl.sum(b * b, axis=0)), eps)
    an = a / na
    bn = b / nb
    res = tl.sum(an * bn, axis=0)
    tl.store(out_ptr + row, res)


@triton.jit
def _cos_self_selected_rows_kernel(
    x_ptr,          # *T, 2D row-major (R, C), row stride C
    idx_ptr,        # selected row indices, length K
    out_ptr,        # *T, shape (K,)
    R, C, K,
    x_row_stride,
    eps,
    BLOCK_C: tl.constexpr,
):
    k = tl.program_id(0)
    src = tl.load(idx_ptr + k)
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    rb = x_ptr + src * x_row_stride
    a = tl.load(rb + offs_c, mask=cmask, other=0.0)
    b = tl.load(rb + offs_c, mask=cmask, other=0.0)
    na = tl.maximum(tl.sqrt(tl.sum(a * a, axis=0)), eps)
    nb = tl.maximum(tl.sqrt(tl.sum(b * b, axis=0)), eps)
    an = a / na
    bn = b / nb
    res = tl.sum(an * bn, axis=0)
    tl.store(out_ptr + k, res)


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
        shape = list(x.shape)
        K = int(index.shape[0])
        fdt = x.dtype
        eps = 1e-8

        if x.dim() == 2 and dim == 1:
            R, C = shape
            out = torch.empty((R,), device=x.device, dtype=fdt)
            BK = triton.next_power_of_2(max(1, K))
            _cos_self_selected_cols_kernel[(R,)](
                x, index, out, R, C, K, C, eps, BLOCK_K=BK
            )
            return out

        if x.dim() == 2 and dim == 0:
            R, C = shape
            out = torch.empty((K,), device=x.device, dtype=fdt)
            BC = triton.next_power_of_2(max(1, C))
            _cos_self_selected_rows_kernel[(K,)](
                x, index, out, R, C, K, C, eps, BLOCK_C=BC
            )
            return out

        raise NotImplementedError(
            "ModelNew kernel supports the 2D dim in {0,1} episode layout"
        )

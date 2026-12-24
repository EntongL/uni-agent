import torch
import triton
import triton.language as tl


@triton.jit
def _index_select_cosine_dim1_kernel(
    x_ptr, idx_ptr, out_ptr,
    R, C, L,
    x_row_stride,
    BLK_L: tl.constexpr,
):
    pid_r = tl.program_id(0)
    offs_l = tl.arange(0, BLK_L)
    mask_l = offs_l < L
    sel_col = tl.load(idx_ptr + offs_l, mask=mask_l, other=0)
    v = tl.load(x_ptr + pid_r * x_row_stride + sel_col, mask=mask_l, other=0.0)
    v2 = v * v
    s = tl.sum(tl.where(mask_l, v2, 0.0), axis=0)
    nrm = tl.sqrt(s)
    den = nrm * nrm
    den = tl.maximum(den, 1e-12)
    val = s / den
    tl.store(out_ptr + pid_r, val)


@triton.jit
def _index_select_cosine_dim0_kernel(
    x_ptr, idx_ptr, out_ptr,
    R, C, L,
    x_row_stride,
    BLK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    offs_l = tl.arange(0, BLK_L)
    mask_l = offs_l < L
    sel_row = tl.load(idx_ptr + offs_l, mask=mask_l, other=0)
    v = tl.load(x_ptr + sel_row * x_row_stride + pid_c, mask=mask_l, other=0.0)
    v2 = v * v
    s = tl.sum(tl.where(mask_l, v2, 0.0), axis=0)
    nrm = tl.sqrt(s)
    den = nrm * nrm
    den = tl.maximum(den, 1e-12)
    val = s / den
    tl.store(out_ptr + pid_c, val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.dim = dim
        self.index = index

    def forward(self, x):
        idx = self.index
        L = idx.numel()
        dev = x.device
        if x.dim() == 2:
            R, C = x.shape
            if self.dim == 1:
                out = torch.empty((R,), device=dev, dtype=x.dtype)
                BLK_L = triton.next_power_of_2(max(1, L))
                grid = (R,)
                _index_select_cosine_dim1_kernel[grid](
                    x, idx, out, R, C, L, x.stride(0), BLK_L=BLK_L)
                return out
            out = torch.empty((C,), device=dev, dtype=x.dtype)
            BLK_L = triton.next_power_of_2(max(1, L))
            grid = (C,)
            _index_select_cosine_dim0_kernel[grid](
                x, idx, out, R, C, L, x.stride(0), BLK_L=BLK_L)
            return out
        raise NotImplementedError("only 2D reference shapes supported by fused kernel")

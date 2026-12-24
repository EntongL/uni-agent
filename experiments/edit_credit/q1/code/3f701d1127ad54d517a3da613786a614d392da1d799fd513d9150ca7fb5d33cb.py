import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_1d_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Full 1D inclusive scan over the whole tensor (dim == 0, 1-D tensor).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    cs = tl.cumsum(x, axis=0)
    cs = cs - 1.0
    tl.store(out_ptr + offs, cs, mask=mask)


@triton.jit
def _cumsum_sub1_row_kernel(x_ptr, out_ptr, ROW_STRIDE, COL_STRIDE,
                            N, BLOCK_SIZE: tl.constexpr):
    # One program per row: inclusive scan along the last axis (dim == -1 / 1).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * ROW_STRIDE
    x = tl.load(base + offs * COL_STRIDE, mask=mask, other=0.0)
    cs = tl.cumsum(x, axis=0)
    cs = cs - 1.0
    obase = out_ptr + row * ROW_STRIDE
    tl.store(obase + offs * COL_STRIDE, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 0:
            x = x.unsqueeze(0)
            squeeze_last = True
        else:
            squeeze_last = False

        dtype = self.dtype if self.dtype is not None else x.dtype
        d = self.dim
        ndim = x.dim()
        if d < 0:
            d = ndim + d
        if d >= ndim:
            d = ndim - 1

        if d == ndim - 1:
            N = x.shape[d]
            out = torch.empty_like(x, dtype=dtype)
            rows = x.numel() // max(N, 1)
            BLOCK_SIZE = triton.next_power_of_2(N)
            _cumsum_sub1_row_kernel[(rows,)](
                x, out,
                x.stride(d - 1) if d >= 1 else 1,
                x.stride(d),
                N,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        else:
            # Flatten all axes except the last; scan the full flattened vector.
            flat = x.reshape(-1, x.shape[d])
            N = flat.numel()
            out = torch.empty_like(flat, dtype=dtype)
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(N, BLOCK_SIZE),)
            _cumsum_sub1_1d_kernel[grid](
                flat, out, N, BLOCK_SIZE=BLOCK_SIZE,
            )
            out = out.reshape(x.shape)

        if squeeze_last:
            out = out.squeeze(-1)
        return out

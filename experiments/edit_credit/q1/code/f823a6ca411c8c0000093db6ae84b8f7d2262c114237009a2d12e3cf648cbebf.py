import torch
import triton
import triton.language as tl


@triton.jit
def _sort_dim_kernel(x_ptr, out_ptr, R, C, M, BLOCK_M: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    # gather column c of row r (row-major): element [r, c + m]
    x = tl.load(x_ptr + (r * C + c + offs) * M, mask=mask, other=0.0)
    idx = tl.arange(0, BLOCK_M)
    x = tl.where(mask, x, float('inf'))
    # tl.sort is ascending and stable (ties -> smallest index) matching torch stable=True
    s = tl.sort(x)
    # sin of the sorted positions; for pad slots position index (idx) is out-of-range -> masked
    pos = tl.arange(0, BLOCK_M)
    sinv = tl.sin(pos.to(tl.float32))
    tl.store(out_ptr + (r * C + c + offs) * M, sinv, mask=mask)


@triton.jit
def _sin_flat_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.sin(v), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def _axis(self, ndim):
        # interpret self.input_size robustly: for ndim-2 it is the column axis (==1)
        # whether read as a size or as the axis itself.
        if self.input_size in (0, ndim - 1):
            return 1
        return self.input_size

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        axis = self._axis(ndim)
        dev = x.device
        out = torch.empty_like(x)
        if ndim == 2 and axis == 1:
            R, C, M = x.shape[0], x.shape[1], x.shape[2]
            BM = triton.next_power_of_2(M)
            grid = (R, C)
            _sort_dim_kernel[grid](x, out, R, C, M, BLOCK_M=BM)
        else:
            N = x.numel()
            BS = 1024
            grid = (triton.cdiv(N, BS),)
            _sin_flat_kernel[grid](x, out, N, BLOCK_SIZE=BS)
        return out

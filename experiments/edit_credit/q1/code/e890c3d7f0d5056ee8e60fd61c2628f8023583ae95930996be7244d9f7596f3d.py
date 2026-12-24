import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(
    x_ptr, out_ptr,
    axis_len,
    stride_axis,
    BLOCK: tl.constexpr,
):
    # Each program handles one row (fixed offset along the reduction axis)
    # and sequentially scans the contiguous axis dimension.
    row = tl.program_id(0)

    offs = tl.arange(0, BLOCK)
    running = 0.0
    for start in range(0, axis_len, BLOCK):
        idx = start + offs
        mask = idx < axis_len
        x = tl.load(x_ptr + row * stride_axis + idx, mask=mask, other=0.0)
        total_before = running
        block_prefix = tl.cumsum(x, axis=0)
        running = running + tl.sum(x, axis=0)
        vals = total_before + block_prefix
        tl.store(out_ptr + row * stride_axis + idx, vals - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=self.dtype)
        ndim = x.dim()
        axis = self.dim % ndim
        axis_len = x.shape[axis]
        stride_axis = x.stride(axis)
        n_rows = x.numel() // axis_len
        BLOCK = triton.next_power_of_2(axis_len) if axis_len > 0 else 1
        grid = (n_rows,)
        _cumsum_sub1_kernel[grid](
            x, out, axis_len, stride_axis, BLOCK=BLOCK,
        )
        return out

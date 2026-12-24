import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    src_ptr, dst_ptr,
    inner_size, repeat_times,
    BLOCK: tl.constexpr,
):
    plane_idx = tl.program_id(0)
    src_row = plane_idx // repeat_times
    for off in range(0, inner_size, BLOCK):
        vals = tl.load(src_ptr + src_row * inner_size + off + tl.arange(0, BLOCK))
        tl.store(dst_ptr + plane_idx * inner_size + off + tl.arange(0, BLOCK), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        rows = x.shape[0]
        inner_size = x.numel() // rows
        out_shape = (rows * self.repeat_times,) + tuple(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        grid = (rows * self.repeat_times,)
        _repeat_interleave_kernel[grid](x, out, inner_size, self.repeat_times, BLOCK=4096)
        return out

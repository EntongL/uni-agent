import torch
import triton
import triton.language as tl


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        repeat_times = self.repeat_times
        shape = x.shape
        inner_size = 1
        for s in shape[1:]:
            inner_size *= s
        out_shape = (shape[0] * repeat_times,) + tuple(shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        grid = (shape[0] * repeat_times,)
        _repeat_interleave_kernel[grid](x, out, inner_size, repeat_times)
        return out


@triton.jit
def _repeat_interleave_kernel(x_ptr, out_ptr, inner_size, repeat_times, TILE: tl.constexpr = 4096):
    row = tl.program_id(0)
    src_row = row // repeat_times
    for off in range(0, inner_size, TILE):
        idx = tl.arange(0, TILE)
        mask = off + idx < inner_size
        vals = tl.load(x_ptr + src_row * inner_size + off + idx, mask=mask)
        tl.store(out_ptr + row * inner_size + off + idx, vals, mask=mask)

import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    src_ptr, out_ptr, inner_size, repeat_times,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    src_row = row // repeat_times
    cols = tl.arange(0, TILE)
    vals = tl.load(src_ptr + src_row * inner_size + cols)
    tl.store(out_ptr + row * inner_size + cols, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0] * self.repeat_times
        inner_size = x.shape[1] * x.shape[2] * x.shape[3]
        out_shape = (rows,) + tuple(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        TILE = inner_size
        grid = (rows,)
        _repeat_interleave_kernel[grid](x, out, inner_size, self.repeat_times,
                                        TILE=TILE)
        return out

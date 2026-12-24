import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_remainder_kernel(
    x_ptr,
    out_ptr,
    n_out,
    repeat_times: tl.constexpr,
    remainder_divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    for start in range(pid * BLOCK, n_out, total * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_out
        src_row = offs // repeat_times
        x = tl.load(x_ptr + src_row, mask=mask, other=0.0)
        # remainder(x, d) = x - d * trunc(x / d)
        q = x / remainder_divisor
        q = tl.where(q < 0.0, q + 1.0, q)
        q = tl.floor(q)
        y = x - remainder_divisor * q
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times: int, remainder_divisor: int):
        super().__init__()
        self.repeat_times = repeat_times
        self.remainder_divisor = remainder_divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_in = x.shape[0]
        n_out = n_in * self.repeat_times
        out = torch.empty(n_out, *x.shape[1:], dtype=x.dtype, device=x.device)
        x_flat = x.reshape(n_in, -1)
        out_flat = out.reshape(n_out, -1)
        total = n_out * x_flat.shape[1]
        BLOCK = 1024
        grid = (256,)
        _repeat_interleave_remainder_kernel[grid](
            x_flat,
            out_flat,
            total,
            self.repeat_times,
            self.remainder_divisor,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

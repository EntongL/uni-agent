import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_remainder_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    repeat_times,
    remainder_divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = M * repeat_times * N

    for start in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        flat = offs
        out_idx = flat // N
        in_idx = out_idx // repeat_times
        in_off = in_idx * N + (flat % N)
        x = tl.load(x_ptr + in_off, mask=mask, other=0.0)
        y = tl.fmod(x, remainder_divisor)
        tl.store(out_ptr + flat, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times: int, remainder_divisor: int):
        super(ModelNew, self).__init__()
        self.repeat_times = repeat_times
        self.remainder_divisor = remainder_divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty((M * self.repeat_times, N), device=x.device, dtype=x.dtype)
        total = M * self.repeat_times * N
        BLOCK = 1024
        grid = (256,)
        _repeat_interleave_remainder_kernel[grid](
            x,
            out,
            M,
            N,
            self.repeat_times,
            self.remainder_divisor,
            BLOCK=BLOCK,
        )
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_remainder_kernel(
    x_ptr,
    out_ptr,
    n_in,
    inner,
    repeat_times,
    remainder_divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out = n_in * repeat_times
    total = n_out * inner
    rd = tl.cast(remainder_divisor, tl.float32)
    for start in range(pid * BLOCK, total, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        row = offs // inner
        col = offs % inner
        src = row // repeat_times
        val = tl.load(x_ptr + src * inner + col, mask=mask, other=0.0)
        # fmod semantics: sign follows the dividend (matches torch.remainder)
        q = tl.math.floor(tl.math.div_rn(val, rd))
        val = val - q * rd
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times: int, remainder_divisor: int):
        super(ModelNew, self).__init__()
        self.repeat_times = repeat_times
        self.remainder_divisor = remainder_divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_in = x.shape[0]
        inner = x.numel() // n_in if n_in else 0
        n_out = n_in * self.repeat_times
        out = torch.empty(n_out, *x.shape[1:], dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _repeat_interleave_remainder_kernel[grid](
            x,
            out,
            n_in,
            inner,
            self.repeat_times,
            self.remainder_divisor,
            BLOCK=BLOCK,
        )
        return out

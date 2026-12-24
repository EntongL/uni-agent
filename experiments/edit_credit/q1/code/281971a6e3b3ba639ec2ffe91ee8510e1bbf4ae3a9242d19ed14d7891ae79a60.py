import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n, repeats, nan_to_num,
    BLOCK: tl.constexpr,
):
    # x has n elements. out has n * repeats elements.
    # out[i * repeats + r] = nan_to_num(x[i]) for r in [0, repeats)
    idx = tl.program_id(0)
    # each program handles one source element idx, writes repeats outputs
    val = tl.load(x_ptr + idx)
    # NaN is the only value not equal to itself
    is_nan = (val != val)
    val = tl.where(is_nan, nan_to_num, val)
    # write repeats copies
    base = idx * repeats
    offs = tl.arange(0, BLOCK)
    mask = offs < repeats
    tl.store(out_ptr + base + offs, tl.broadcast_to(val, (BLOCK,)), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        out = torch.empty((n * self.repeats,), dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(self.repeats))
        _repeat_interleave_nan_to_num_kernel[(n,)](
            x, out, n, self.repeats, self.nan_to_num, BLOCK=BLOCK,
        )
        return out

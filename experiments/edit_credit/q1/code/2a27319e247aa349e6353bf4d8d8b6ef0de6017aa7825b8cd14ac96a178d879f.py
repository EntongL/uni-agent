import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_clip_kernel(
    x_ptr, out_ptr, n, repeat_times, min_val, max_val, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    out_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = out_idx < n * repeat_times
    src_idx = out_idx // repeat_times
    vals = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, min_val), max_val)
    tl.store(out_ptr + out_idx, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times, min_val, max_val):
        super().__init__()
        self.repeat_times = repeat_times
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n * self.repeat_times,), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(n * self.repeat_times, BLOCK),)
        _repeat_interleave_clip_kernel[grid](
            x, out, n, self.repeat_times, self.min_val, self.max_val, BLOCK=BLOCK
        )
        return out

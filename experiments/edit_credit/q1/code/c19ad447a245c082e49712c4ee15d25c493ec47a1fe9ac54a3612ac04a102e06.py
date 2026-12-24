import torch
import triton
import triton.language as tl


@triton.jit
def _clip_max_kernel(x_ptr, out_ptr, clip_value, max_value, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.minimum(x, clip_value)
    result = tl.max(x, axis=0)
    result = tl.minimum(result, max_value)
    tl.store(out_ptr + row * N + offs, tl.full((BLOCK,), result, dtype=x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n_rows = shape[0]
        n_cols = x.numel() // n_rows
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(n_cols)
        _clip_max_kernel[(n_rows,)](
            x, out, self.clip_value, self.max_value, n_cols, BLOCK=BLOCK
        )
        return out

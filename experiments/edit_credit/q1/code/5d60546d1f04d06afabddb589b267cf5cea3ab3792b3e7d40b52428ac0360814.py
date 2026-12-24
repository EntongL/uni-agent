import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_abs_kernel(x_ptr, out_ptr, min_val, max_val, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        mask = offset < n_elements
        idx = offset + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + idx, mask=mask)
        # Match this NPU backend's torch.clip(x, min_val, max_val):
        # values strictly inside (min_val, max_val) are zeroed, the rest kept.
        x = tl.where((x > min_val) & (x < max_val), 0.0, x)
        # torch.where(x < 0, x * -1, x): absolute value
        x = tl.where(x < 0, x * -1, x)
        tl.store(out_ptr + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return out
        grid = (256,)
        _clip_abs_kernel[grid](
            x,
            out,
            self.min_val,
            self.max_val,
            n,
            BLOCK=1024,
        )
        return out

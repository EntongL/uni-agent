import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_min_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    min_value,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        a = tl.load(x1_ptr + offsets, mask=mask)
        b = tl.load(x2_ptr + offsets, mask=mask)
        y = a - b
        y = tl.maximum(y, min_value)
        tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, min_value):
        super().__init__()
        self.min_value = float(min_value)

    def forward(self, x_tensor_1, x_tensor_2):
        out = torch.empty_like(x_tensor_1)
        n = x_tensor_1.numel()
        grid = (256,)
        _sub_clamp_min_kernel[grid](
            x_tensor_1,
            x_tensor_2,
            out,
            self.min_value,
            n,
            BLOCK=1024,
            num_warps=4,
        )
        return out

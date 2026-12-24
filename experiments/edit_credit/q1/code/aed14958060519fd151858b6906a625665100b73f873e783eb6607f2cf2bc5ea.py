import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_min_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    n_elements,
    min_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, n_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        a = tl.load(x1_ptr + offs, mask=mask, other=0.0)
        b = tl.load(x2_ptr + offs, mask=mask, other=0.0)
        res = a - b
        res = tl.maximum(res, min_value)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, min_value):
        super().__init__()
        self.in_features = in_features
        self.min_value = float(min_value)

    def forward(self, x_tensor_1, x_tensor_2):
        out = torch.empty_like(x_tensor_1)
        n_elements = x_tensor_1.numel()
        grid = (256,)
        BLOCK = 1024
        _sub_clamp_min_kernel[grid](
            x_tensor_1,
            x_tensor_2,
            out,
            n_elements,
            self.min_value,
            BLOCK=BLOCK,
        )
        return out

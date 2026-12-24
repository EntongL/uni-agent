import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sub_clamp_min_kernel(x1_ptr, x2_ptr, out_ptr, n_elements, min_value,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        a = tl.load(x1_ptr + offsets, mask=mask)
        b = tl.load(x2_ptr + offsets, mask=mask)
        result = a - b
        result = tl.maximum(result, min_value)
        tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, min_value):
        super().__init__()
        self.in_features = in_features
        self.min_value = min_value

    def forward(self, x_tensor_1, x_tensor_2):
        x1 = x_tensor_1.contiguous()
        x2 = x_tensor_2.contiguous()
        out = torch.empty_like(x1)
        n_elements = x1.numel()
        BLOCK = 1024
        grid = (256,)
        _sub_clamp_min_kernel[grid](
            x1, x2, out, n_elements, self.min_value,
            BLOCK=BLOCK,
        )
        return out

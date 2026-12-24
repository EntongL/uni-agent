import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _xor_kernel(a_ptr, b_ptr, out_ptr, total_elements,
                BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for chunk in range(pid * BLOCK, total_elements, num_progs * BLOCK):
        idx = chunk + tl.arange(0, BLOCK)
        mask = idx < total_elements
        a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.int32)
        b = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.int32)
        result = (a ^ b).to(tl.float32)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        x = x.contiguous()
        other = self.other.contiguous()
        total_elements = x.numel()

        # Use PyTorch BatchNorm for exact numerical match with reference
        normed = self.batch_norm(x)

        out = torch.empty_like(x)

        BLOCK = 4096
        grid = (256,)

        _xor_kernel[grid](
            normed, other, out, total_elements,
            BLOCK=BLOCK,
        )
        return out

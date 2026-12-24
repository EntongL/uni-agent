import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _xor_kernel(
    a_ptr, b_ptr, out_ptr, num_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = num_progs * BLOCK
    start = pid * BLOCK
    for off in range(start, num_elements, stride):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < num_elements
        a = tl.load(a_ptr + idx, mask=mask, other=0.0)
        b = tl.load(b_ptr + idx, mask=mask, other=0.0)
        result = (a.to(tl.int32) ^ b.to(tl.int32)).to(tl.float32)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        # Compute BatchNorm in PyTorch to match exact floating point behavior
        bn_out = self.batch_norm(x)
        out = torch.empty_like(x)
        num_elements = x.numel()
        grid = (256,)
        BLOCK = 4096

        _xor_kernel[grid](
            bn_out, self.other, out, num_elements,
            BLOCK=BLOCK,
        )
        return out

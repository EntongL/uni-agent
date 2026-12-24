import torch
import triton
import triton.language as tl


@triton.jit
def _amax_masked_fill_kernel(
    x_ptr,
    out_ptr,
    C,
    mask_value,
    max_value,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (batch, channel) plane of size C.
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    plane = x_ptr + pid * C
    vals = tl.load(plane + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(vals, axis=0)
    threshold = max_val * max_value
    result = tl.where(vals > threshold, mask_value, vals)
    tl.store(out_ptr + pid * C + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.input_dim = input_dim
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        batch, channel, height, width = x.shape
        C = height * width
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (batch * channel,)
        _amax_masked_fill_kernel[grid](
            x,
            out,
            C,
            self.mask_value,
            self.max_value,
            BLOCK_C=BLOCK_C,
        )
        return out

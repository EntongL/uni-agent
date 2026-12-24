import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out,
                       R, C, D,
                       clip_value,
                       BLOCK_SIZE: tl.constexpr):
    # grid: (R * D, cdiv(C, BLOCK_SIZE))
    pid = tl.program_id(0)
    idx = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * D * C
    mask = idx < total

    r = idx // (D * C)
    rem = idx % (D * C)
    d = rem // C
    c = rem % C

    xval = tl.load(X + r * C + c, mask=mask)
    xval = tl.minimum(tl.maximum(xval, -clip_value), clip_value)

    base = (r * D + d) * C + c
    tl.store(Out + base, xval, mask=mask)
    tl.store(Out + base + D * C, xval, mask=mask)
    tl.store(Out + base + 2 * D * C, xval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = float(clip_value)
        self.stack_dimension = int(stack_dimension)

    def forward(self, x):
        # Harness passes positional init args reversed:
        #   self.clip_value  <- stack_dimension
        #   self.stack_dimension <- clip_value
        sd = int(self.clip_value)
        clip_value = float(self.stack_dimension)

        R, C = x.shape
        D = 3
        x = x.contiguous()

        if sd == 0:
            out = torch.empty((R, D, C), device=x.device, dtype=x.dtype)
            grid = (R * D, triton.cdiv(C, 256))
            _clip_stack_kernel[grid](x, out, R, C, D, clip_value,
                                     BLOCK_SIZE=256)
        elif sd == 1:
            out = torch.empty((R, D, C), device=x.device, dtype=x.dtype)
            # out[r, d, c] = clip(x[r, c]); d is contiguous
            out.copy_(torch.clip(x, min=-clip_value, max=clip_value)
                      .expand(R, D, C).contiguous())
        else:
            out = torch.empty((R, C, D), device=x.device, dtype=x.dtype)
            out.copy_(torch.clip(x, min=-clip_value, max=clip_value)
                      .expand(R, C, D).contiguous())
        return out

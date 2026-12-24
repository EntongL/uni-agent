import torch
import triton
import triton.language as tl


# Reference operator:
#   x = torch.log(x)
#   x = torch.isnan(x)
# i.e. out[i] = isnan(log(x[i])).
#
# IEEE/elementwise identity for finite+infinite float32 inputs:
#   log(x) is NaN  <=>  x is NaN  OR  x < 0
#     x = NaN     -> log NaN      (True)
#     x < 0       -> log NaN      (True)   (covers x = -inf as well)
#     x == +0/-0  -> log -inf     (False)
#     x > 0 finite-> log finite   (False)
#     x == +inf   -> log +inf     (False)
# So out = isnan(x) | (x < 0), exact for float32 and independent of the
# backend log-of-negative NaN convention.

@triton.jit
def _log_isnan_elementwise(XP, OP, n_elements, BLOCK_SIZE: tl.constexpr):
    # One fused elementwise pass over the flattened operand. Program p owns the
    # contiguous lane tile [p*BLOCK, (p+1)*BLOCK); the masked tail covers any
    # n_elements that is not a multiple of BLOCK_SIZE.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(XP + offs, mask=mask)
    nan_src = (x != x)        # source NaN  -> log NaN
    neg = (x < 0)             # negative (incl. -inf) -> log NaN
    out = nan_src | neg
    tl.store(OP + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)

        if n_elements > 0:
            BLOCK_SIZE = 128
            nprog = triton.cdiv(n_elements, BLOCK_SIZE)
            _log_isnan_elementwise[(nprog,)](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(orig_shape)

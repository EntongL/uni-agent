import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_where_kernel(
    x_ptr, v_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    # Reference (all int32):
    #   x_xor = torch.bitwise_xor(x, v)          # int32, real `^`
    #   out   = torch.where(x_xor > 0, x, x_xor) # int32 select
    #
    # torch.where on integer tensors keeps the integer dtype (int32), so the
    # reference output is an int32 tensor whose value is exactly
    #     sel = (x ^ v) > 0 ? x : (x ^ v)
    # which is computed here with pure integer arithmetic.  No float
    # conversion is performed, so the result is bit-exact int32 and matches
    # the reference dtype (the harness does `output - output_new`, which
    # requires both to be int32 tensors, not a mixed list).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel

    x = tl.load(x_ptr + offs, mask=mask, other=0)
    v = tl.load(v_ptr + offs, mask=mask, other=0)

    x_xor = x ^ v
    sel = tl.where(x_xor > 0, x, x_xor)  # int32, exact

    tl.store(out_ptr + offs, sel, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = int(bitwise_xor_value)

    def forward(self, x):
        x = x.contiguous()
        # Match the reference dtype: torch.where on int32 tensors -> int32.
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        numel = x.numel()
        v = torch.tensor(self.bitwise_xor_value, dtype=x.dtype, device=x.device)
        _bitwise_xor_where_kernel[(triton.cdiv(numel, 1024),)](
            x, v, out, numel, BLOCK=1024,
        )
        return out

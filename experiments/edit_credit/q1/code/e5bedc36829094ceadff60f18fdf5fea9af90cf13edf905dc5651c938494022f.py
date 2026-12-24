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
    # computed here with pure integer arithmetic (bit-exact int32, no float
    # conversion, so it matches the reference dtype for `output - output_new`).
    #
    # Materialization: the result is BOTH written with tl.store (into the
    # caller's pre-allocated buffer) AND returned as the kernel's output.
    # Returning the computed value is the reliable materialization path on
    # this NPU backend (storing into a pre-allocated buffer alone left the
    # output buffer un-materialized / read back as a Python list).  The
    # host returns the tensor the kernel produced.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel

    x = tl.load(x_ptr + offs, mask=mask, other=0)
    v = tl.load(v_ptr + offs, mask=mask, other=0)

    x_xor = x ^ v
    sel = tl.where(x_xor > 0, x, x_xor)  # int32, exact

    tl.store(out_ptr + offs, sel, mask=mask)
    return sel


class ModelNew(nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = int(bitwise_xor_value)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        numel = x.numel()
        v = torch.tensor(self.bitwise_xor_value, dtype=x.dtype, device=x.device)
        res = _bitwise_xor_where_kernel[(triton.cdiv(numel, 1024),)](
            x, v, out, numel, BLOCK=1024,
        )
        if isinstance(res, torch.Tensor):
            return res
        return out

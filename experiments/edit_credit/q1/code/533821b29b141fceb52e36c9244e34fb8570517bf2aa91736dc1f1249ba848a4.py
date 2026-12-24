import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_bitwise_xor_kernel(
    X_ptr, XV_ptr, OUT_ptr,
    n_elements,
    xv_period,  # number of elements in one broadcast slice of xv (3*32*32 = 3072)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # x flat index -> xv flat index via broadcast period
    xv_off = offs % xv_period

    x = tl.load(X_ptr + offs, mask=mask)
    xv = tl.load(XV_ptr + xv_off, mask=mask)

    # torch.sign(x) in float then .type(int64) == truncation toward zero of {-1,0,1}
    # equals (x>0) - (x<0) as int64
    pos = (x > 0).to(tl.int64)
    neg = (x < 0).to(tl.int64)
    sign_int = pos - neg

    # self.xor_value.type(torch.int64): float32 -> int64 value cast (trunc toward zero)
    xv_int = xv.to(tl.int64)

    res = sign_int ^ xv_int
    tl.store(OUT_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, xor_value_shape):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.xor_value_shape = tuple(xor_value_shape)
        # mirror reference parameter so .npu()/state_dict parity holds; kernel reads it
        self.xor_value = nn.Parameter(torch.randn(xor_value_shape))

    def forward(self, x):
        x = x.contiguous()
        xv = self.xor_value.contiguous()

        # x shape: (B, C, H, W); xv shape: (C, H, W)
        # broadcast period = number of elements in xv
        xv_period = xv.numel()
        n_elements = x.numel()

        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_bitwise_xor_kernel[grid](
            x, xv, out,
            n_elements,
            xv_period,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

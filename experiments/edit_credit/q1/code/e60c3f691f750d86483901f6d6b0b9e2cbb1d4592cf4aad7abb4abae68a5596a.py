import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_u8_kernel(
    x8_ptr,
    out_ptr,
    n_elements,
    mod_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    msk = offs < n_elements

    # x8_ptr is a uint8 view of the bool source: byte 0/1, never a DT_BOOL tensor.
    b = tl.load(x8_ptr + offs, mask=msk, other=0).to(tl.float32)
    # logical_not on the 0/1 bit, kept entirely in fp32.
    lnf = tl.where(b > 0.5, 0.0, 1.0)
    # scalar fmod in fp32; mod_value is a plain fp32 kernel argument.
    res = tl.math.fmod(lnf, mod_value.to(tl.float32))

    tl.store(out_ptr + offs, res, mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        ne = int(xc.numel())
        out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)
        if ne <= 0:
            return out

        # Reinterpret the 1-byte bool storage as uint8 so no DT_BOOL tensor enters
        # the kernel graph; torch.bool and torch.uint8 share the same 1-byte layout.
        x8 = xc.view(torch.uint8)

        BS = 1024
        grid = (triton.cdiv(ne, BS),)
        _ln_fmod_u8_kernel[grid](x8, out, ne, self.mod_value, BLOCK_SIZE=BS)
        return out

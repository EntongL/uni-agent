import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(XB, OUT, MOD_F, n_elements, BLOCK_SIZE: tl.constexpr):
    # XB: int8 view of the original bool tensor (True->1, False->0)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    b = tl.load(XB + offs, mask=mask, other=0).to(tl.float32)
    # logical_not on 0/1 payload == 1 - b ; result in {0.0, 1.0}
    lnv = 1.0 - b
    # IEEE fmod for the non-negative lnv against positive MOD_F:
    # fmod(a, m) = a - floor(a / m) * m   (exact while a < m, general otherwise)
    q = tl.floor(lnv / MOD_F)
    res = lnv - q * MOD_F
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        numel = x.numel()
        dev = x.device
        # bool payload is 1 byte per element; cast to int8 (True->1, False->0)
        # so the kernel never hands a DT_BOOL tensor to an NPU numeric op.
        xb = x.reshape(-1).to(torch.int8)
        out_flat = torch.empty((numel,), dtype=torch.float32, device=dev)
        if numel > 0:
            BLOCK_SIZE = 128
            grid = (triton.cdiv(numel, BLOCK_SIZE),)
            mod_f = float(self.mod_value)
            _ln_fmod_kernel[grid](xb, out_flat, mod_f, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(shape)

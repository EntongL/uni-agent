import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(
    x_ptr,            # int8 view of bool storage (1 byte per element, 0/1)
    out_ptr,          # float32 output
    n_elements,
    mod_value,        # fp32 scalar
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # raw byte of the bool element (0 or 1)
    raw = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.int32)

    # logical_not: True(1) -> False(0), False(0) -> True(1); promote to fp32
    ln = (raw == 0).to(tl.float32)

    # fmod(ln, mod_value) matching IEEE/PyTorch: a - b * trunc(a / b)
    q = ln / mod_value
    q_trunc = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    res = ln - mod_value * q_trunc

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        n = xc.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        if n == 0:
            return out
        # bool storage is 1 byte/element; expose as int8 for a safe Triton pointer
        xbyte = xc.view(torch.int8)
        BLOCK_SIZE = 128
        nprog = triton.cdiv(n, BLOCK_SIZE)
        _ln_fmod_kernel[(nprog,)](
            xbyte, out, n, self.mod_value, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

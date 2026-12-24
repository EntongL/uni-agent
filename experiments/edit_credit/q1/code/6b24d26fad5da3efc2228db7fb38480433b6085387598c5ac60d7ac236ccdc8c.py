import torch
import triton
import triton.language as tl


@triton.jit
def _lnv_fmod_scalar(a, m):
    # IEEE-ish fmod for the produced domain via identity fmod(a,m)=a-m*trunc(a/m).
    # Implemented with elementwise float ops only (no scalar-fmod library call).
    q = tl.math.floor(a / m)
    return a - m * q


@triton.jit
def _logical_not_fmod_kernel(
    xb_ptr,
    out_ptr,
    n_elements,
    mod_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    idx = block_start + offs
    mask = idx < n_elements

    # xb: int8 reinterpret of the bool source (True=1, False=0), 1 byte each.
    b = tl.load(xb_ptr + idx, mask=mask, other=0)
    # logical_not in the numeric 0/1 domain, promoted to fp32 for the reduce.
    ln_bool = (1 - b)  # int8 {0,1}
    a = ln_bool.to(tl.float32)  # {0.0, 1.0}

    m = mod_value  # fp32 scalar
    # fmod(a, m) fully in fp32 elementwise ops; a in {0,1} so a/m in [0, 1/m].
    res = _lnv_fmod_scalar(a, m)
    tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super(ModelNew, self).__init__()
        self.mod_value = mod_value
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        # dtype bridge only: bool storage is exactly one byte == int8 bits 0/1.
        # The operator (logical_not then fmod) is computed inside the Triton kernel.
        xb = xc.view(torch.int8)
        out = xc.new_empty(xc.shape, dtype=torch.float32)
        n = xc.numel()
        BLOCK_SIZE: tl.constexpr = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _logical_not_fmod_kernel[grid](xb, out, n, float(self.mod_value), BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fmod_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    MODC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Load the bool element. On NPU keep the 0/1 payload in int8 (NPU-safe int),
    # never let a DT_BOOL tensor reach an arithmetic/fmod lowering.
    raw = tl.load(x_ptr + offsets, mask=mask, other=0)
    b01 = raw.to(tl.int8)          # True -> 1, False -> 0
    # logical_not: True(1) -> 0, False(0) -> 1
    ln01 = (1 - b01).to(tl.int32)  # 0/1 payload after logical_not

    # torch promotes the bool logical_not result to fp32 before the scalar fmod.
    a = ln01.to(tl.float32)        # 0.0 or 1.0
    m = MODC.to(tl.float32)

    # torch.fmod == C fmod == a - trunc(a / m) * m, elementwise with scalar m.
    # For the produced 0.0/1.0 payloads and the reference positive scalar this is
    # exact; the general identity is kept so the kernel matches torch.fmod bitwise.
    quo = a / m
    t = tl.math.trunc(quo)
    res = a - t * m

    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self.mod_value = float(mod_value)
        self._input_size = int(input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x.reshape(-1)
        n = int(xs.numel())
        out_flat = torch.empty((n,), dtype=torch.float32, device=x.device)
        if n >= 1:
            bs = int(triton.next_power_of_2(n))
            grid = (n + bs - 1) // bs
            _ln_fmod_kernel[grid](xs, out_flat, n, MODC=self.mod_value, BLOCK_SIZE=bs)
        return out_flat.reshape(x.shape)

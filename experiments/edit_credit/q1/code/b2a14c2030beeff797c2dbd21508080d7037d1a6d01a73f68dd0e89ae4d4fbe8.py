import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    eq = (x == y)
    # torch.eq -> bool elementwise; torch.clamp(bool, 0.0, 1.0) promotes to float32:
    # True -> 1.0, False -> 0.0.
    res = tl.where(eq, 1.0, 0.0)

    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        xc = x.contiguous()
        yc = y.contiguous()

        # Reference: torch.clamp(torch.eq(x, y), min=0.0, max=1.0) -> float32 tensor
        # of 1.0 where x==y else 0.0, shaped like broadcast(x, y) (here same shape).
        out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)

        n_elements = out.numel()
        if n_elements == 0:
            return out

        BLOCK_SIZE = 1024
        needed = triton.cdiv(n_elements, BLOCK_SIZE)

        # Keep grid <= 65535 programs (invalid coreDim above that). Grow block if needed.
        MAX_PROGS = 65535
        if needed > MAX_PROGS:
            BLOCK_SIZE = triton.cdiv(n_elements, MAX_PROGS)
            BLOCK_SIZE = 1 << (BLOCK_SIZE - 1).bit_length()
            needed = triton.cdiv(n_elements, BLOCK_SIZE)

        grid = (needed,)
        _eq_clamp_kernel[grid](xc, yc, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

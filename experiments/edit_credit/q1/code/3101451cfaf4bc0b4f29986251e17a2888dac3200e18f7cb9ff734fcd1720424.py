import torch
import triton
import triton.language as tl


@triton.jit
def _square_amax_kernel(X, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    # Each program handles a contiguous chunk of the flattened tensor.
    # Computes local amax of squares then atomic_max into scalar OUT.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(X + offs, mask=mask)
    xsq = x * x
    local_max = tl.max(tl.where(mask, xsq, float('-inf')))
    tl.atomic_max(OUT, local_max)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_flat = x.contiguous().view(-1)
        total_elems = x_flat.numel()
        out_dtype = x_flat.dtype

        # Output scalar tensor in same dtype as reference (torch.amax of square keeps dtype)
        # squares >= 0 and at least one element, so 0 init is a valid lower bound for amax.
        out = torch.zeros((), device=x.device, dtype=out_dtype)

        BLOCK_SIZE = 1024
        num_programs = triton.cdiv(total_elems, BLOCK_SIZE)
        if num_programs > 65535:
            num_programs = 65535

        _square_amax_kernel[(num_programs,)](x_flat, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)

        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []

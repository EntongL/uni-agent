import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    lx = tl.log(x)
    # isinf: value equals +inf or -inf. Use bit trick: sign flip removes sign bit.
    # For float32, +inf = 0x7F800000, -inf = 0xFF800000. Flip sign bit -> both become 0x7F800000.
    lx_int = lx.to(tl.int32, bitcast=True)
    sign_bit = lx_int & 0x80000000
    flipped = sign_bit ^ lx_int  # xor to clear sign bit
    inf_mag = 0x7F800000
    result = (flipped == inf_mag)
    tl.store(out_ptr + offs, result, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if numel == 0:
            return out
        BLOCK_SIZE = _next_pow2(numel)
        _log_isinf_kernel[(1,)](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out

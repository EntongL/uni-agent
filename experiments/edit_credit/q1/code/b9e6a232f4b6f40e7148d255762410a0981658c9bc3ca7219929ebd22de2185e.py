import torch
import triton
import triton.language as tl


@triton.jit
def _splitmix32(x):
    x = (x + 0x9E3779B9) & 0xFFFFFFFF
    x = ((x ^ ((x >> 16) & 0xFFFF)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ ((x >> 13) & 0xFFFF)) * 0xC2B2AE35) & 0xFFFFFFFF
    x = (x ^ ((x >> 16) & 0xFFFF)) & 0xFFFFFFFF
    return x


@triton.jit
def _uniform01(gi_i32):
    h = _splitmix32(gi_i32)
    hi = (h >> 8) & 0xFFFFFF
    return hi.to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _rem_bern_kernel(
    x_ptr, out_ptr,
    n_elements,
    divisor, probability,
    salt,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    xv = tl.load(x_ptr + offs, mask=mask)

    q = tl.floor(xv / divisor)
    r = xv - divisor * q

    p = r * probability

    idx_i32 = (offs.to(tl.int32, bitcast=False)) ^ salt
    u = _uniform01(idx_i32)

    take = u < p
    y = tl.where(take, 1.0, 0.0)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, probability):
        super().__init__()
        self._divisor = float(divisor)
        self._probability = float(probability)

    def forward(self, x):
        x = x.contiguous()
        numel = int(x.numel())
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        if numel == 0:
            return out

        divisor = self._divisor
        probability = self._probability

        BLOCK_SIZE = 1024
        nprog = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        if nprog > 65535:
            nprog = 65535
            need = (numel + nprog - 1) // nprog
            b = 1
            while b < need:
                b <<= 1
            BLOCK_SIZE = b
            nprog = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
            if nprog > 65535:
                nprog = 65535

        salt = (int(x.data_ptr() & 0xFFFFFF) ^ (numel * 0x9E37)) & 0x7FFFFFFF

        _rem_bern_kernel[(nprog,)](
            x, out, numel,
            divisor, probability,
            salt,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

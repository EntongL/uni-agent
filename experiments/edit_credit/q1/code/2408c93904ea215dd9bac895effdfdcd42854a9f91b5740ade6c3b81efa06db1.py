import torch
import triton
import triton.language as tl


@triton.jit
def _stable_sort_radix_kernel(
    X,            # *fp32 input [M, N]
    OUT,          # *fp32 output [M, N] (values)
    RANK,         # *i32 rank buffer [M, N]
    N,
    BLOCK_SIZE: tl.constexpr,
    RADIX_BITS: tl.constexpr,
):
    pid = tl.program_id(0)
    row = X + pid * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(row + offs, mask=mask, other=float("-inf"))
    keyf = tl.where(mask, x, float("-inf"))
    # monotone map of finite fp32 -> uint32: 0x80000000 + (u ^ ((u >> 31) & 0x7fffffff))
    u = keyf.to(tl.uint32, bitcast=True)
    mkey = (0x80000000 + (u ^ ((u >> 31) & 0x7FFFFFFF))).to(tl.uint64)
    # add tiebreak rank so that equal values keep ascending original index order
    key = mkey + offs.to(tl.uint64)

    base = RANK + pid * N
    rank = offs.to(tl.int32)
    for b in tl.static_range(RADIX_BITS):
        shift = 60 - 4 * b
        digit = ((key >> shift) & 0xF).to(tl.int32)
        cnt = tl.zeros((BLOCK_SIZE,), tl.int32)
        for d in tl.static_range(16):
            cnt += tl.where(digit == d, 1, 0).to(tl.int32)
        csum = tl.cumsum(cnt) - cnt
        tl.store(base + offs, csum.to(tl.int32), mask=mask)
        tl.debug_barrier()
        pos = tl.load(base + offs, mask=mask, other=0)
        tl.store(base + (offs + 16 * pos), digit, mask=mask)
        tl.debug_barrier()
        newpos = tl.load(base + (offs + 16 * digit), mask=mask, other=0)
        tl.store(base + offs, newpos.to(tl.int32), mask=mask)
        tl.debug_barrier()
        rank = tl.load(base + offs, mask=mask, other=0)
        key = ((key >> 4) | ((key & 0xF) << 60))

    tl.store(OUT + pid * N + rank, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            M, N = 1, x.shape[0]
        else:
            M, N = x.shape
        x2 = x.reshape(M, N)
        out = torch.empty_like(x2)
        rank = torch.empty((M, N), device=x2.device, dtype=torch.int32)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        RADIX_BITS = max(1, (64 - BLOCK_SIZE.bit_length() + 1) // 4)
        _stable_sort_radix_kernel[(M,)](
            x2, out, rank, N,
            BLOCK_SIZE=BLOCK_SIZE, RADIX_BITS=RADIX_BITS,
        )
        return out.reshape(x.shape)

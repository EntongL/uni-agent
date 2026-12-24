import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_ge_kernel(x_ptr, out_ptr, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=m)
    tl.store(out_ptr + row * N + offs, x >= threshold, mask=m)


@triton.jit
def _argsort_ge_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Ascending argsort of x along the last (N) dim for each row.
    # Build a value-major / index-minor composite key, sort ascending in-register,
    # then recover the original (lowest) indices.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=m, other=float("-inf"))
    x = tl.where(m, x, float("-inf"))

    # Map float32 -> monotone ordered key (uint32 semantics) via int64:
    #   sign bit set  -> flip all 32 bits
    #   sign bit clear-> set bit 31
    vbits = x.to(tl.int32, bitcast=True)
    sign = (vbits < 0)
    # do all bit flips in int64 to avoid int32 overflow of ~
    v64 = vbits.to(tl.int64) & 0xFFFFFFFF
    flipped = (~v64) & 0xFFFFFFFF
    poskey = (v64 | 0x80000000) & 0xFFFFFFFF
    vkey = tl.where(sign, flipped, poskey)

    # composite key: value-major (high 32), index-minor (low 32), ascending.
    key = (vkey << 32) | offs.to(tl.int64)
    skey, _ = tl.sort(key, 0, descending=False)
    idx = skey & 0xFFFFFFFF
    tl.store(out_ptr + row * N + offs, idx.to(tl.int64), mask=m)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        if x.dim() == 1:
            B, N = 1, x.shape[0]
        else:
            B, N = x.shape[-2], x.shape[-1]
        x2 = x.reshape(B, N)
        dev = x.device
        BS = triton.next_power_of_2(N)

        mask = torch.empty((B, N), dtype=torch.bool, device=dev)
        idx = torch.empty((B, N), dtype=torch.int64, device=dev)

        _mask_ge_kernel[(B,)](x2, mask, self.threshold, N, BLOCK_SIZE=BS)
        _argsort_ge_kernel[(B,)](x2, idx, N, BLOCK_SIZE=BS)

        if x.dim() == 1:
            return mask.reshape(-1), idx.reshape(-1)
        return mask, idx

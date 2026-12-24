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
    # Ascending argsort of x along the last (N) dim for each row, computed with real
    # Triton ops: build a (value, index) tie-broken 64-bit key, sort in-register, and
    # recover the original indices.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=m, other=float("-inf"))
    x = tl.where(m, x, float("-inf"))

    vbits = x.to(tl.int32, bitcast=True)
    vkey = tl.where(vbits < 0, (~vbits) + 1, vbits)  # monotone ordered uint per float32
    vkey = tl.where(m, vkey, 0)

    # tie-broken composite key (value-major, index-minor), ascending; recover index via
    # tl.flip + ascending sort + flip.
    key = (vkey.to(tl.int64) << 32) | offs.to(tl.int64)
    key = tl.flip(key)
    skey, _ = tl.sort(key, 0, descending=True)
    key = tl.flip(skey)
    idx = key & 0xFFFFFFFF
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

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_ge_kernel(x_ptr, out_ptr, threshold, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask)
    ge = x >= threshold
    tl.store(out_ptr + row * N + offs, ge, mask=mask)


@triton.jit
def _argsort_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x = tl.where(mask, x, float("-inf"))

    vbits = x.to(tl.int32, bitcast=True)
    vkey = tl.where(vbits < 0, (~vbits) + 1, vbits)

    key = (vkey.to(tl.int64) << 32) | offs.to(tl.int64)
    key = tl.flip(key)
    skey, _ = tl.sort(key, 0, descending=True)
    val_idx = skey & 0xFFFFFFFF
    tl.store(out_ptr + row * N + offs, val_idx, mask=mask)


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
        BLOCK_SIZE = triton.next_power_of_2(N)

        mask_out = torch.empty((B, N), dtype=torch.bool, device=dev)
        idx_out = torch.empty((B, N), dtype=torch.int64, device=dev)

        _mask_ge_kernel[(B,)](x2, mask_out, self.threshold, N, BLOCK_SIZE=BLOCK_SIZE)
        _argsort_kernel[(B,)](x2, idx_out, N, BLOCK_SIZE=BLOCK_SIZE)

        if x.dim() == 1:
            return mask_out.reshape(-1), idx_out.reshape(-1)
        return mask_out, idx_out

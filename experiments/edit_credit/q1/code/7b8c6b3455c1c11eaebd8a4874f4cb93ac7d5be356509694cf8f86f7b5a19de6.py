import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ls_stack_kernel(S_ptr, out_ptr, D0, D1, D2, AX, axis_len, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < axis_len

    if AX == 0:
        j = row // D2
        k = row % D2
        base = j * D2 + k
        stride = D1 * D2
    elif AX == 1:
        i = row // D2
        k = row % D2
        base = i * D1 * D2 + k
        stride = D2
    else:
        i = row // D1
        j = row % D1
        base = i * D1 * D2 + j * D2
        stride = 1

    ptrs = S_ptr + (base + offs_n * stride)
    x = tl.load(ptrs, mask=mask_n, other=float('-inf'))

    xmax = tl.max(x, 0)
    expx = tl.exp(x - xmax)
    expx = tl.where(mask_n, expx, 0.0)
    ssum = tl.sum(expx, 0)
    logsum = xmax + tl.log(ssum)

    result = tl.where(mask_n, x - logsum, 0.0)
    tl.store(out_ptr + (base + offs_n * stride), result, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        probe = torch.empty(0)
        try:
            probe = probe.npu()
        except Exception:
            pass
        dev = probe.device
        moved = [t if t.device == dev else t.to(dev) for t in x]
        stacked = torch.stack(moved, dim=dim)
        stacked = stacked.contiguous()
        D0, D1, D2 = stacked.shape[0], stacked.shape[1], stacked.shape[2]
        AX = dim
        if AX == 0:
            axis_len = D0
            row_count = D1 * D2
        elif AX == 1:
            axis_len = D1
            row_count = D0 * D2
        else:
            axis_len = D2
            row_count = D0 * D1
        BLOCK_N = triton.next_power_of_2(axis_len)
        out = torch.empty((D0, D1, D2), dtype=stacked.dtype, device=stacked.device)
        _ls_stack_kernel[(row_count,)](stacked, out, D0, D1, D2, AX, axis_len, BLOCK_N=BLOCK_N)
        return out

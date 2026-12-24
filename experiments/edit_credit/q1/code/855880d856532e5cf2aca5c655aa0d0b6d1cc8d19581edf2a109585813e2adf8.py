import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(x_ptr, out_ptr, stride_row, M, N,
                        BLOCK: tl.constexpr):
    # Fixed grid of 256 programs; each loops over rows via tl.num_programs(0).
    # Computes sum(softmax(x_row)) = sum(exp(x_row - max(x_row))) per row.
    # Each row has N elements along the softmax dimension.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    for r in range(pid, M, nprog):
        row_ptr = x_ptr + r.to(tl.int64) * stride_row
        x = tl.load(row_ptr + offs, mask=mask, other=float("-inf"))
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        e = tl.where(mask, e, 0.0)
        s = tl.sum(e, axis=0)
        tl.store(out_ptr + r, s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Reference: softmax(dim=1) then sum(dim=1)
        # Input shape: (B, C, D1, D2, ...)
        # Softmax and sum are along dim=1 (size C)
        # Output shape: (B, D1, D2, ...)
        shape = x.shape
        if x.dim() == 1:
            N = x.shape[0]
            x2 = x
            stride_row = 1
            out_flat = torch.empty(1, dtype=x.dtype, device=x.device)
            M = 1
        elif x.dim() == 2:
            N = x.shape[1]
            x2 = x
            stride_row = N
            out_flat = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
            M = x.shape[0]
        else:
            # (B, C, D1, D2, ...): move dim 1 to the end
            N = x.shape[1]
            perm = list(range(1, x.dim())) + [0]
            x_perm = x.permute(perm).contiguous()
            x2 = x_perm.reshape(-1, N)
            stride_row = N
            M = x2.shape[0]
            out_flat = torch.empty(M, dtype=x.dtype, device=x.device)
            out_shape = list(shape)
            del out_shape[1]

        BLOCK = triton.next_power_of_2(N)
        grid = (256,)
        _softmax_sum_kernel[grid](
            x2, out_flat, stride_row, M, N, BLOCK=BLOCK,
            num_warps=4
        )

        if x.dim() == 1:
            return out_flat
        elif x.dim() == 2:
            return out_flat
        else:
            return out_flat.reshape(out_shape)

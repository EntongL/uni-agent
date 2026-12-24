import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt(x_ptr, out_ptr, S, eps, BLOCK_SIZE: tl.constexpr):
    # One program per argmax group.  A group is the contiguous run of S
    # elements at x_ptr + pid*S (the row-major layout after the host-side
    # permute+flatten that puts the argmax dim last).  We compute the FIRST
    # index of the maximum (torch.argmax semantics) with a per-element
    # tl.argmax, then store rsqrt(that_index + eps).  This matches the
    # reference: torch.rsqrt(torch.argmax(x, dim, keepdim) + 1e-10).
    pid = tl.program_id(0)
    base = x_ptr + pid * S

    best_val = float('-inf')
    best_idx = 0

    for start in range(0, S, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < S
        v = tl.load(base + offs, mask=mask, other=float('-inf'))

        # argmax over the whole row so far, then keep the FIRST (smallest)
        # index among elements equal to the max.  start_inclusive=False makes
        # the comparison strictly-less-than, so the earlier index wins a tie.
        gmax = tl.max(v, 0)
        idx = tl.where(v == gmax, offs, S + BLOCK_SIZE)
        first = tl.min(idx, 0)
        gi = tl.argmax(idx, 0, start_inclusive=False)
        first = tl.where(gi == 0, first, tl.min(idx, 0))

        # Merge this tile's first-max with the running best (earlier wins).
        if gmax > best_val:
            best_val = gmax
            best_idx = first
        else:
            best_idx = tl.where(first < best_idx, first, best_idx)

    val = tl.rsqrt(best_idx.to(tl.float32) + eps)
    tl.store(out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        D = x.dim()
        dim = self.dim
        if dim < 0:
            dim = D + dim
        keepdim = self.keepdim
        S = x.shape[dim]

        # Permute so the argmax dim is the last (contiguous) axis, then flatten
        # the leading dims into one contiguous row per argmax group.
        perm = [i for i in range(D) if i != dim] + [dim]
        x2 = x.permute(perm).contiguous()
        flat = x2.reshape(-1, S)
        out = torch.empty(flat.shape[0], device=x.device, dtype=x.dtype)

        grid = (out.numel(),)
        _argmax_rsqrt[grid](flat, out, S, 1e-10, BLOCK_SIZE=128)

        # Reshape the flat (M,) buffer back to the reference output shape and
        # return a real torch.Tensor (never a Python list).
        if keepdim:
            out_shape = list(x.shape)
            out_shape[dim] = 1
        else:
            out_shape = [x.shape[i] for i in range(D) if i != dim]
        return out.reshape(out_shape)

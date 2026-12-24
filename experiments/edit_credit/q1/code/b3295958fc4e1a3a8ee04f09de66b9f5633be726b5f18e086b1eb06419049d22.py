import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt(x_ptr, out_ptr, S, eps, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * S
    best_idx = 0
    best_val = float('-inf')
    for start in range(0, S, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < S
        v = tl.load(base + offs, mask=mask, other=float('-inf'))
        is_better = (v > best_val) | ((v == best_val) & (offs < best_idx))
        new_idx = tl.where(is_better, offs, best_idx)
        new_val = tl.where(is_better, v, best_val)
        best_idx = tl.max(new_idx, 0)
        best_val = tl.max(new_val, 0)
    val = tl.rsqrt(best_val + eps)
    tl.store(out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        D = x.dim()
        dim = self.dim
        if dim < 0:
            dim = D + dim
        S = x.shape[dim]

        # Permute so the argmax dim is the last (contiguous) axis, then flatten
        # the leading dims into one contiguous row per argmax group.
        perm = [i for i in range(D) if i != dim] + [dim]
        x2 = x.permute(perm).contiguous()
        flat = x2.reshape(-1, S)
        out = torch.empty(flat.shape[0], device=x.device, dtype=x.dtype)

        grid = (out.numel(),)
        _argmax_rsqrt[grid](flat, out, S, 1e-10, BLOCK_SIZE=128)

        if self.keepdim:
            out_shape = list(x.shape)
            out_shape[dim] = 1
            out = out.reshape(out_shape)
        else:
            out_shape = [x.shape[i] for i in range(D) if i != dim]
            out = out.reshape(out_shape)
        return out

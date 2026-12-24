import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr, B, S, D, P, BLOCK_J: tl.constexpr):
    # out[s, j, k] = x[j, s, k] / ( sum_j |x[j, s, k]|^p )^(1/p)
    pid_s = tl.program_id(0)
    pid_k = tl.program_id(1)
    if pid_s >= S or pid_k >= D:
        return
    offs_j = tl.arange(0, BLOCK_J)
    # x[j, s, k] contiguous: base + (j * S + pid_s) * D + pid_k
    base = (pid_s * D) + pid_k
    ptrs = x_ptr + offs_j * (S * D) + base
    mask = offs_j < B
    vals = tl.load(ptrs, mask=mask, other=0.0)
    if P == 1:
        norm = tl.sum(tl.abs(vals), axis=0)
    else:
        av = tl.abs(vals)
        powp = tl.where(mask, tl.power(av, P), 0.0)
        norm = tl.sum(powp, axis=0)
        norm = tl.power(norm, 1.0 / P)
    out_vals = vals / norm
    # write out[s, j, k] contiguous: base + (s * B + j) * D + k
    obase = (pid_s * B) * D + pid_k
    tl.store(out_ptr + offs_j * D + obase, out_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), dtype=x.dtype, device=x.device)
        BLOCK_J = max(16, triton.next_power_of_2(B))
        _transpose_normalize_kernel[(S, D)](
            x, out, B, S, D, self.p,
            BLOCK_J=BLOCK_J,
        )
        return out

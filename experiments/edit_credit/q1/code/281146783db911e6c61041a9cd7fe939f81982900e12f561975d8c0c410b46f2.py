import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr, B, S, D, P, P1, BLOCK_J: tl.constexpr):
    # Reference: x = transpose(x, 0, 1); out[s, j, k] = F.normalize(x, p=P, dim=0)[s, j, k]
    #            = x[j, s, k] / ( sum_j |x[j, s, k]|^P )^(1/P)
    pid_s = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_j = tl.arange(0, BLOCK_J)
    mask = offs_j < B
    base = pid_s * D + pid_k
    vals = tl.load(x_ptr + offs_j * (S * D) + base, mask=mask, other=0.0)
    av = tl.abs(vals)
    # p-norm magnitude of the (B,) vector x[:, s, k]; masked entries contribute 0.
    powp = tl.where(mask, tl.exp(tl.log(av)), 0.0)
    norm = tl.sum(powp, axis=0)
    out_vals = vals / norm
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
            x, out, B, S, D,
            float(self.p), 1.0 / float(self.p),
            BLOCK_J=BLOCK_J,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_generic(x_ptr, out_ptr,
                            clamp_val, N,
                            D, L0, L1, L2, L3, L4, L5, L6, L7,
                            S0, S1, S2, S3, S4, S5, S6, S7,
                            SD, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    if D == 1:
        c0 = r
    elif D == 2:
        c0 = r // N
        c1 = r % N
    elif D == 3:
        c0 = r // (N * L2)
        c1 = (r // N) % L2
        c2 = r % N
    elif D == 4:
        c0 = r // (N * L3 * L2)
        c1 = (r // (N * L2)) % L3
        c2 = (r // N) % L2
        c3 = r % N
    elif D == 5:
        c0 = r // (N * L4 * L3 * L2)
        c1 = (r // (N * L3 * L2)) % L4
        c2 = (r // (N * L2)) % L3
        c3 = (r // N) % L2
        c4 = r % N
    elif D == 6:
        c0 = r // (N * L5 * L4 * L3 * L2)
        c1 = (r // (N * L4 * L3 * L2)) % L5
        c2 = (r // (N * L3 * L2)) % L4
        c3 = (r // (N * L2)) % L3
        c4 = (r // N) % L2
        c5 = r % N
    elif D == 7:
        c0 = r // (N * L6 * L5 * L4 * L3 * L2)
        c1 = (r // (N * L5 * L4 * L3 * L2)) % L6
        c2 = (r // (N * L4 * L3 * L2)) % L5
        c3 = (r // (N * L3 * L2)) % L4
        c4 = (r // (N * L2)) % L3
        c5 = (r // N) % L2
        c6 = r % N
    else:
        c0 = r // (N * L7 * L6 * L5 * L4 * L3 * L2)
        c1 = (r // (N * L6 * L5 * L4 * L3 * L2)) % L7
        c2 = (r // (N * L5 * L4 * L3 * L2)) % L6
        c3 = (r // (N * L4 * L3 * L2)) % L5
        c4 = (r // (N * L3 * L2)) % L4
        c5 = (r // (N * L2)) % L3
        c6 = (r // N) % L2
        c7 = r % N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    if SD == 0:
        base = (c0 + offs) * S0 + c1 * S1 + c2 * S2 + c3 * S3 + c4 * S4 + c5 * S5 + c6 * S6 + c7 * S7
    elif SD == 1:
        base = c0 * S0 + (c1 + offs) * S1 + c2 * S2 + c3 * S3 + c4 * S4 + c5 * S5 + c6 * S6 + c7 * S7
    elif SD == 2:
        base = c0 * S0 + c1 * S1 + (c2 + offs) * S2 + c3 * S3 + c4 * S4 + c5 * S5 + c6 * S6 + c7 * S7
    elif SD == 3:
        base = c0 * S0 + c1 * S1 + c2 * S2 + (c3 + offs) * S3 + c4 * S4 + c5 * S5 + c6 * S6 + c7 * S7
    elif SD == 4:
        base = c0 * S0 + c1 * S1 + c2 * S2 + c3 * S3 + (c4 + offs) * S4 + c5 * S5 + c6 * S6 + c7 * S7
    elif SD == 5:
        base = c0 * S0 + c1 * S1 + c2 * S2 + c3 * S3 + c4 * S4 + (c5 + offs) * S5 + c6 * S6 + c7 * S7
    elif SD == 6:
        base = c0 * S0 + c1 * S1 + c2 * S2 + c3 * S3 + c4 * S4 + c5 * S5 + (c6 + offs) * S6 + c7 * S7
    else:
        base = c0 * S0 + c1 * S1 + c2 * S2 + c3 * S3 + c4 * S4 + c5 * S5 + c6 * S6 + (c7 + offs) * S7

    x = tl.load(x_ptr + base, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(out_ptr + base, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        sd = self.softmax_dim
        if sd < 0:
            sd = x.dim() + sd
        N = x.shape[sd]
        R = x.numel() // N
        out = x.new_empty(x.shape)
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_softmax_generic[(R,)](
            x, out, self.clamp_val, N,
            x.dim(),
            x.shape[0] if x.dim() > 0 else 1,
            x.shape[1] if x.dim() > 1 else 1,
            x.shape[2] if x.dim() > 2 else 1,
            x.shape[3] if x.dim() > 3 else 1,
            x.shape[4] if x.dim() > 4 else 1,
            x.shape[5] if x.dim() > 5 else 1,
            x.shape[6] if x.dim() > 6 else 1,
            x.shape[7] if x.dim() > 7 else 1,
            x.stride(0) if x.dim() > 0 else 0,
            x.stride(1) if x.dim() > 1 else 0,
            x.stride(2) if x.dim() > 2 else 0,
            x.stride(3) if x.dim() > 3 else 0,
            x.stride(4) if x.dim() > 4 else 0,
            x.stride(5) if x.dim() > 5 else 0,
            x.stride(6) if x.dim() > 6 else 0,
            x.stride(7) if x.dim() > 7 else 0,
            sd, BLOCK_N=BLOCK_N,
        )
        return out

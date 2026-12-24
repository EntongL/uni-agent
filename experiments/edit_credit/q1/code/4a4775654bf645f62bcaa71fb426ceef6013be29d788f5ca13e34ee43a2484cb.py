import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_threshold_kernel(T, O, THRESHOLD,
                                M, C, D, E,
                                ROWS,
                                BR: tl.constexpr, BC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BR + tl.arange(0, BR)
    offs_c = pid_c * BC + tl.arange(0, BC)

    r_ok = offs_r < ROWS
    c_ok = offs_c < D * E
    m2 = r_ok[:, None] & c_ok[None, :]

    m = offs_r // C
    i = offs_r % C
    j = offs_c // E
    e = offs_c % E
    sj = C - 1 - j

    src = ((m * C + i) * D + sj) * E + e
    vals = tl.load(T + src, mask=m2, other=0.0)
    tl.store(O + src, vals > THRESHOLD, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        M, C, D, E = t.shape
        out = torch.empty((M, C, D, E), dtype=torch.bool, device=t.device)

        ROWS = M * C
        BR = 128
        BC = 64

        gr = ROWS // BR + (1 if ROWS % BR else 0)
        gc = (D * E) // BC + (1 if (D * E) % BC else 0)

        _transpose_threshold_kernel[(gr, gc)](
            t, out, threshold, M, C, D, E, ROWS,
            BR=BR, BC=BC,
        )
        return out

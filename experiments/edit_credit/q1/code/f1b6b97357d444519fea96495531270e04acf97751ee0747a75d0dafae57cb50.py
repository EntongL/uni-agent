import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_flatten_kernel(X, OUT,
                        C, S,
                        C2,        # C // 2
                        OS,        # C2 * S  (output row length)
                        BLOCK_J: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_j = offs_j < OS

    # decompose flattened output index j -> (i, s) within the GLU-split half
    i = offs_j // S
    s = offs_j % S

    # input base pointer for this batch row
    xbase = X + pid_n * (C * S)
    a_ptrs = xbase + i * S + s
    b_ptrs = xbase + (i + C2) * S + s

    a = tl.load(a_ptrs, mask=mask_j, other=0.0)
    b = tl.load(b_ptrs, mask=mask_j, other=0.0)

    sig = 1.0 / (1.0 + tl.exp(-b))
    res = a * sig

    o_ptrs = OUT + pid_n * OS + offs_j
    tl.store(o_ptrs, res, mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        B, C, S = x.shape
        C2 = C // 2
        OS = C2 * S
        out = torch.empty((B, OS), device=x.device, dtype=x.dtype)

        BLOCK_J = 128
        num_j_blocks = triton.cdiv(OS, BLOCK_J)

        _glu_flatten_kernel[(B, num_j_blocks)](
            x, out, C, S, C2, OS, BLOCK_J=BLOCK_J
        )
        return out

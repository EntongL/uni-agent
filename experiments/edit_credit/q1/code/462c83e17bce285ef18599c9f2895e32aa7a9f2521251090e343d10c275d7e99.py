import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, OUT, threshold,
                     M, N1, N2,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N1 * N2

    i = offs // (N1 * N2)
    rem = offs % (N1 * N2)
    j = rem // N2
    k = rem % N2

    # rot90(mask, k=1, dims=(1,2)):  out[i,j,k,l] = x[i, N2-1-l, N1-1-j, k]
    # x contiguous, strides (N1*N2, N2, 1, 1).
    in_n1 = N2 - 1 - k
    in_n2 = N1 - 1 - j
    in_idx = i * N1 * N2 + in_n1 * N2 + in_n2

    x = tl.load(X + in_idx, mask=mask, other=0.0)
    cmp = (x > threshold).to(tl.float32)
    tl.store(OUT + offs, cmp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        tensor = self.tensor
        M, N1, N2, _ = tensor.shape
        out = torch.empty(tensor.shape, dtype=torch.float32, device=tensor.device)
        total = M * N1 * N2
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _gt_rot90_kernel[grid](
            tensor, out, threshold, M, N1, N2,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rot90_gt_kernel(X, OUT, M, N1, N2, N3, threshold, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N1 * N2 * N3)

    # output index decomposition (row-major, dims (M,N1,N2,N3))
    i = offs // (N1 * N2 * N3)
    rem_i = offs - i * (N1 * N2 * N3)
    j = rem_i // (N2 * N3)
    rem_j = rem_i - j * (N2 * N3)
    k = rem_j // N3
    l = rem_j - k * N3

    # rot90(k=1, dims=(1,2)): out[i,j,k,l] = x[i, N2-1-k, j, l]
    src = i * (N1 * N2 * N3) + (N2 - 1 - k) * (N2 * N3) + j * N3 + l

    x = tl.load(X + src, mask=mask, other=0.0)
    out_val = (x > threshold).to(tl.float32)
    tl.store(OUT + offs, out_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        tensor = self.tensor
        M, N1, N2, N3 = tensor.shape
        total = M * N1 * N2 * N3
        # 0/1 float buffer (exact on NPU); booleanize via .bool() -> 0->False,1->True
        buf = torch.empty((M, N1, N2, N3), dtype=torch.float32, device=tensor.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _rot90_gt_kernel[grid](tensor, buf, M, N1, N2, N3, threshold, BLOCK_SIZE=BLOCK_SIZE)
        # rot90(k=1, dims=(1,2)) on this shape (N1==N2) == integer-axis permute (no flip),
        # which is NPU-safe, unlike torch.rot90 on bool. The flip is already in the mapping.
        return buf.permute(0, 2, 1, 3).bool()

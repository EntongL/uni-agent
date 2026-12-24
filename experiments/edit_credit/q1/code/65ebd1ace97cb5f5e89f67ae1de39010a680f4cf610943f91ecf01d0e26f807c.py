import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(T, O, THRESHOLD,
                     M, C, D, E,
                     BLOCK_M, BLOCK_I, BLOCK_J, BLOCK_E: tl.constexpr):
    # Reproduce:  out = torch.rot90(mask, k=1, dims=(1, 2))
    #   mask = tensor > THRESHOLD
    #
    # torch.rot90(x, k=1, dims=(1,2)) rotates 90deg CCW:
    #   out[m, i, j, k] = x[m, C-1-j, i, k]
    # mask is a bool tensor; O therefore holds a bool comparison result.
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_e = tl.arange(0, BLOCK_E)

    m = offs_m[:, None, None, None]
    i = offs_i[None, :, None, None]
    j = offs_j[None, None, :, None]
    e = offs_e[None, None, None, :]

    # source coordinate on the C dim is C-1-j (always in range for j in [0, C))
    sj = C - 1 - j

    mask4 = (offs_m[:, None, None, None] < M) & \
            (offs_i[None, :, None, None] < C) & \
            (offs_j[None, None, :, None] < D) & \
            (offs_e[None, None, None, :] < E)

    # flat index into contiguous (M, C, D, E): ((m*C + si)*D + sj)*E + k
    src_flat = ((m * C + i) * D + sj) * E + e
    res = tl.load(T + src_flat, mask=mask4, other=0.0)
    out_val = res > THRESHOLD
    tl.store(O + src_flat, out_val, mask=mask4)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        tensor = self.tensor
        M, C, D, E = tensor.shape
        # bool output, same shape/dtype as torch.rot90(mask, k=1, dims=(1,2))
        out = torch.empty((M, C, D, E), dtype=torch.bool, device=tensor.device)

        BLOCK_M = max(1, triton.next_power_of_2(M))
        BLOCK_I = max(1, triton.next_power_of_2(C))
        BLOCK_J = max(1, triton.next_power_of_2(D))
        BLOCK_E = max(1, triton.next_power_of_2(E))

        grid = (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(C, BLOCK_I),
            triton.cdiv(D, BLOCK_J),
        )
        _gt_rot90_kernel[grid](
            tensor, out, threshold,
            M, C, D, E,
            BLOCK_M=BLOCK_M, BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J, BLOCK_E=BLOCK_E,
        )
        return out

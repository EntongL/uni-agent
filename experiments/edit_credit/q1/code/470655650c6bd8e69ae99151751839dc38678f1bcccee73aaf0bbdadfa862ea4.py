import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(T, O, THRESHOLD,
                     M, C, D, E,
                     BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_E: tl.constexpr):
    # Realize  out[m, i, j, k] = in[i, j, m, k]   (rot90 k=1 over the two leading dims)
    # with i = d and k = e, so per (m, d, e) cell:  out[m, d, e] = in[d, m, e].
    # flat layout [M, C, D, E]: addr = m*(C*D*E) + i*(D*E) + j*E + k
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_e = tl.arange(0, BLOCK_E)

    in_off = offs_d[:, None, None] * (C * D * E) + offs_m[None, :, None] * (D * E) + offs_e[None, None, :]
    out_off = offs_m[:, None, None] * (C * D * E) + offs_d[None, :, None] * (D * E) + offs_e[None, None, :]

    m_mask = offs_m[:, None, None] < M
    d_mask = offs_d[None, :, None] < D
    e_mask = offs_e[None, None, :] < E
    in_mask = m_mask & d_mask & e_mask
    out_mask = m_mask & d_mask & e_mask

    vals = tl.load(T + in_off, mask=in_mask, other=0.0)
    res = vals > THRESHOLD
    tl.store(O + out_off, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        tensor = self.tensor
        M, C, D, E = tensor.shape
        out = torch.empty_like(tensor)

        BLOCK_M = 32
        BLOCK_D = 16
        BLOCK_E = max(16, triton.next_power_of_2(E))
        grid = (triton.cdiv(M, BLOCK_M),)
        _gt_rot90_kernel[grid](
            tensor, out, threshold,
            M, C, D, E,
            BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, BLOCK_E=BLOCK_E,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(x_ptr, e_ptr, out_ptr, M, N, E,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    x_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask_x = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_tile = tl.load(x_ptrs, mask=mask_x, other=float('nan'))

    # For each x element, check membership in elements.
    # Loop over elements in blocks.
    hit = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.int1)
    for e0 in tl.range(0, E, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        mask_e = offs_e < E
        e_vals = tl.load(e_ptr + offs_e, mask=mask_e, other=float('nan'))
        # broadcast compare: x_tile[m,n] == e_vals[e]
        eq = (x_tile[:, :, None] == e_vals[None, None, :])
        # any over e axis
        eq_any = tl.max(tl.where(mask_e[None, None, :], eq, 0).to(tl.int1), axis=2)
        hit = hit | eq_any

    tile_or = tl.max(hit.to(tl.int1))
    # atomic OR into out
    tl.atomic_or(out_ptr + 0, tile_or.to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        M, N = x.shape
        E = elements.shape[0]
        out = torch.zeros(1, dtype=torch.int32, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_E = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isin_any_kernel[grid](x, elements, out, M, N, E,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_E=BLOCK_E)
        result = (out[0] != 0).to(torch.bool)
        return result.reshape(())


def get_inputs():
    x = torch.randn((64, 128))
    elements = torch.randn((128,))
    return [x, elements]


def get_init_inputs():
    return [(64, 128), (128,)]

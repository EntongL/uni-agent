import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(x_ptr, other_ptr, w_ptr, out_ptr,
                         batch_size, input_size, other_size, matmul_cols,
                         BLOCK_B: tl.constexpr, BLOCK_I: tl.constexpr,
                         BLOCK_O: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    b_start = pid * BLOCK_B
    b_off = b_start + tl.arange(0, BLOCK_B)
    b_mask = b_off < batch_size

    # load x tile [BLOCK_B, BLOCK_I]
    i_off = tl.arange(0, BLOCK_I)
    x = tl.load(x_ptr + b_off[:, None] * input_size + i_off[None, :],
                mask=b_mask[:, None], other=0.0)

    # isin: for each (b, i) element, check if x[b,i] is in other
    # Loop over other in chunks to avoid large 3D tensor
    o_off = tl.arange(0, BLOCK_O)
    o_mask = o_off < other_size
    other = tl.load(other_ptr + o_off, mask=o_mask, other=0.0)
    # compare: [BLOCK_B, BLOCK_I, BLOCK_O] -> reduce to [BLOCK_B, BLOCK_I]
    eq = (x[:, :, None] == other[None, None, :]).to(tl.float32)
    isin = tl.max(eq, axis=2)  # [BLOCK_B, BLOCK_I]
    x_masked = isin * b_mask[:, None]

    # matmul: [BLOCK_B, BLOCK_I] x [BLOCK_I, BLOCK_M] -> [BLOCK_B, BLOCK_M]
    m_off = tl.arange(0, BLOCK_M)
    w = tl.load(w_ptr + i_off[:, None] * matmul_cols + m_off[None, :])
    out = tl.dot(x_masked, w)

    out_off = b_off[:, None] * matmul_cols + m_off[None, :]
    tl.store(out_ptr + out_off, out, mask=b_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self._input_size = input_size
        self._other_size = other_size if isinstance(other_size, int) else other_size[0]
        self._matmul_cols = matmul_size[1]

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self._matmul_cols),
                          dtype=torch.float32, device=x.device)
        BLOCK_B = 16
        BLOCK_I = max(32, triton.next_power_of_2(self._input_size))
        BLOCK_O = max(32, triton.next_power_of_2(self._other_size))
        BLOCK_M = max(32, triton.next_power_of_2(self._matmul_cols))
        grid = (triton.cdiv(batch_size, BLOCK_B),)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            batch_size, self._input_size, self._other_size, self._matmul_cols,
            BLOCK_B=BLOCK_B, BLOCK_I=BLOCK_I, BLOCK_O=BLOCK_O, BLOCK_M=BLOCK_M,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    C_in, C_mid, C_out, n_hw, total,
    inv_divisor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    for _ in range(0, total, npg * BLOCK_SIZE):
        mask = offs < total

        # Decompose linear index into (b, c, hw) with layout (B, C, H, W)
        hw = offs % n_hw
        bc = offs // n_hw
        c = bc % C_out
        b = bc // C_out

        # Branchless region selection (no scalar control flow).
        m_x = (c < C_in) & mask
        m_t1 = (c >= C_in) & (c < C_mid) & mask
        m_t2 = (c >= C_mid) & mask

        v_x = tl.load(x_ptr + (b * C_in + c) * n_hw + hw, mask=m_x, other=0.0) * inv_divisor
        v_t1 = tl.load(t1_ptr + (c - C_in), mask=m_t1, other=0.0)
        v_t2 = tl.load(t2_ptr + (c - C_mid), mask=m_t2, other=0.0)

        val = tl.where(m_t2, v_t2, tl.where(m_t1, v_t1, v_x))
        tl.store(out_ptr + offs, val, mask=mask)
        offs = offs + npg * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C_in, H, W = x.shape
        C_mid = self.channels - C_in
        C_out = self.channels
        n_hw = H * W
        total = B * C_out * n_hw

        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        _div_cat_kernel[(256,)](
            x, self.tensor1, self.tensor2, out,
            C_in, C_mid, C_out, n_hw, total,
            1.0 / self.divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

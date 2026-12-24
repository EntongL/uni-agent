import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_pt_kernel(
    X_ptr,   # fp32 (M, N)
    OUT_ptr, # fp32 (M, N)
    N,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_C: tl.constexpr,
    C_STEP: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    ri = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    rj = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    rc = tl.arange(0, BLOCK_C)

    mask_i = ri < N
    mask_j = rj < N

    y = tl.zeros((BLOCK_I, BLOCK_J), tl.float32)
    for s in tl.range(0, N, C_STEP):
        off = s + rc
        m_c = off < N
        a = tl.load(X_ptr + ri[:, None] * N + off[None, :], mask=mask_i[:, None] & m_c[None, :], other=0.0)
        b = tl.load(X_ptr + rj[:, None] * N + off[None, :], mask=mask_j[:, None] & m_c[None, :], other=0.0)
        y += tl.sum(a[:, None, :] * b[None, :, :], axis=2)

    mask_ij = mask_i[:, None] & mask_j[None, :]
    tl.store(OUT_ptr + ri[:, None] * N + rj[None, :], y, mask=mask_ij)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        N = x.shape[1]
        out = torch.empty_like(x)

        BI = 16
        BJ = 16
        BC = 8
        grid = (triton.cdiv(N, BI), triton.cdiv(N, BJ))
        _mul_pt_kernel[grid](x, out, N, BLOCK_I=BI, BLOCK_J=BJ, BLOCK_C=BC, C_STEP=BC)

        return out

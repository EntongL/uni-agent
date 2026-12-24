import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, IDX, P, OUT, S, M, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE
    offs_c = col0 + tl.arange(0, BLOCK_SIZE)
    mask = offs_c < M

    idx_val = tl.load(IDX + row)          # scalar gathered column for this row
    xval = tl.load(X + row * S + idx_val)  # x[row, idx_val]
    p = tl.load(P + offs_c, mask=mask)     # param[m]

    out = xval * p
    tl.store(OUT + row * M + offs_c, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        B, S = x.shape
        M = self.param_dict["param_0"].shape[-1]
        K = indices.shape[1]

        out = torch.empty((B, M), dtype=x.dtype, device=x.device)
        param = self.param_dict["param_0"].reshape(-1).contiguous()
        idx0 = indices.reshape(B, K)[:, 0].contiguous()

        BLOCK_SIZE = 64
        grid = (B, triton.cdiv(M, BLOCK_SIZE))
        _gather_mul_kernel[grid](x, idx0, param, out, S, M, BLOCK_SIZE=BLOCK_SIZE)
        return out

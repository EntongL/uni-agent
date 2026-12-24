import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, Y, SCALAR,
                      batch, nf, dim2, dim3,
                      R2, R3,
                      BLOCK_R2: tl.constexpr,
                      BLOCK_R3: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_r2 = tl.program_id(1)
    pid_r3 = tl.program_id(2)

    offs_r2 = pid_r2 * BLOCK_R2 + tl.arange(0, BLOCK_R2)
    offs_r3 = pid_r3 * BLOCK_R3 + tl.arange(0, BLOCK_R3)

    base = pid_b * (nf * dim2 * dim3)
    acc = tl.zeros((BLOCK_R2, BLOCK_R3), dtype=X.dtype.element_ty)
    for k in range(nf):
        row_off = (k * dim2 + offs_r2)[:, None] * dim3 + offs_r3[None, :]
        mask = (offs_r2[:, None] < dim2) & (offs_r3[None, :] < dim3)
        xk = tl.load(X + base + row_off, mask=mask)
        acc += xk

    inv_nf = (1.0 / nf).to(acc.dtype)
    acc = acc * inv_nf

    scalar = tl.load(SCALAR)
    acc = acc * scalar

    out_off = pid_b * (dim2 * dim3) + (offs_r2[:, None] * dim3 + offs_r3[None, :])
    omask = (offs_r2[:, None] < dim2) & (offs_r3[None, :] < dim3)
    tl.store(Y + out_off, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        x = x.contiguous()
        batch, nf, dim2, dim3 = x.shape
        self.scalar_tensor = self.scalar_tensor.to(device=x.device, dtype=x.dtype)

        y = torch.empty((batch, 1, dim2, dim3), device=x.device, dtype=x.dtype)

        BLOCK_R2 = 16
        BLOCK_R3 = 16
        r2_blocks = triton.cdiv(dim2, BLOCK_R2)
        r3_blocks = triton.cdiv(dim3, BLOCK_R3)

        _mean_dim1_kernel[(batch, r2_blocks, r3_blocks)](
            x, y, self.scalar_tensor,
            batch, nf, dim2, dim3,
            dim2, dim3,
            BLOCK_R2=BLOCK_R2, BLOCK_R3=BLOCK_R3,
        )
        return y

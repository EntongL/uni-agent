import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, M, N,
                              BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (h[:, None] < M) & (w[None, :] < N)

    # Reproduce torch.linspace(-1, 1, n) in fp32, then cast to the input dtype
    # exactly as torch does for linspace (compute in float32, store as target dtype).
    step_f = (2.0 / (N - 1)).to(x_ptr.dtype.element_ty)
    gx = (-1.0 + step_f * w.to(x_ptr.dtype.element_ty))[None, :]
    gy = (-1.0 + step_f * h.to(x_ptr.dtype.element_ty))[:, None]

    offs = h[:, None] * M + w[None, :]
    x_val = tl.load(x_ptr + offs, mask=mask)
    val = x_val * gx * gy
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        M = self.grid_shape[0]
        N = self.grid_shape[1]
        out = torch.empty_like(x)
        x2 = x.reshape(-1, M * N)
        out2 = out.reshape(-1, M * N)

        BLOCK_H = 8
        BLOCK_W = 32
        grid = (triton.cdiv(M, BLOCK_H), triton.cdiv(N, BLOCK_W))
        _meshgrid_linspace_kernel[grid](x2, out2, M, N,
                                        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out

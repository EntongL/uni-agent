import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, M,
                              BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (h[:, None] < M) & (w[None, :] < M)

    # Reproduce torch.linspace(-1, 1, M) == arange(M)/(M-1)*2 - 1 in fp32.
    # arange is exact in fp32 for small M; division by the constant (M-1) and
    # the *2-1 fold exactly like torch's linspace.
    inv = (1.0 / (M - 1)).to(tl.float32)
    gy = (h.to(tl.float32) * inv * 2.0 - 1.0)[:, None]
    gx = (w.to(tl.float32) * inv * 2.0 - 1.0)[None, :]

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
        assert M == N, "square spatial grid required"
        out = torch.empty_like(x)
        x2 = x.reshape(-1, M * N)
        out2 = out.reshape(-1, M * N)

        BLOCK_H = 8
        BLOCK_W = 32
        grid = (triton.cdiv(M, BLOCK_H), triton.cdiv(N, BLOCK_W))
        _meshgrid_linspace_kernel[grid](x2, out2, M,
                                        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out

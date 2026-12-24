import torch
import triton
import triton.language as tl


@triton.jit
def _any_polar_kernel(X, OUT,
                      M,
                      N_INNER,
                      BLOCK_SIZE: tl.constexpr):
    # Each program handles one row i of shape (M, N_INNER).
    # Compute any(x[i, :]) -> bool -> float v (0.0 or 1.0).
    row = tl.program_id(0)
    base = X + row * N_INNER

    offs = tl.arange(0, BLOCK_SIZE)
    hit = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for start in range(0, N_INNER, BLOCK_SIZE):
        cur = start + offs
        mask = cur < N_INNER
        vals = tl.load(base + cur, mask=mask, other=0.0)
        nz = (vals != 0.0).to(tl.int32)
        hit += nz

    any_scalar = tl.where(tl.max(hit) > 0, 1.0, 0.0)

    # polar(r, theta) with r = theta = any_scalar (0 or 1)
    r = any_scalar
    th = any_scalar
    re = r * tl.cos(th)
    im = r * tl.sin(th)

    # OUT laid out as (M, 2): column 0 = re, column 1 = im
    tl.store(OUT + row * 2 + 0, re)
    tl.store(OUT + row * 2 + 1, im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N_INNER = x.shape[1]
        buf = torch.empty((M, 2), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (M,)
        _any_polar_kernel[grid](x, buf, M, N_INNER, BLOCK_SIZE=BLOCK_SIZE)
        re = buf.select(1, 0)
        im = buf.select(1, 1)
        return torch.complex(re, im)


def get_inputs():
    return [torch.randn(512, 1024)]


def get_init_inputs():
    return [1, (512, 1024)]

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_fhc_kernel(x_ptr, s_ptr, out_ptr,
                     N, HC,
                     BLOCK_HC: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    t0 = pid_t * BLOCK_HC
    ar = t0 + tl.arange(0, BLOCK_HC)
    mask = ar < HC

    base = pid_b * N * HC
    acc = tl.zeros((BLOCK_HC,), dtype=x_ptr.dtype.element_ty)
    for f in range(N):
        offs = base + f * HC + ar
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        acc += vals

    scale = tl.load(s_ptr)
    acc = acc * scale * (1.0 / N)
    tl.store(out_ptr + pid_b * HC + ar, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.register_buffer("scalar_tensor", torch.scalar_tensor(1.0))

    def forward(self, x):
        B, N, H, C = x.shape
        HC = H * C
        out = torch.empty((B, 1, H, C), device=x.device, dtype=x.dtype)
        scalar = self.scalar_tensor.to(device=x.device, dtype=x.dtype)
        BLOCK_HC = triton.next_power_of_2(C)
        n_tiles = (HC + BLOCK_HC - 1) // BLOCK_HC
        x3 = x.view(B, N, HC)
        out2 = out.view(B, HC)
        _mean_fhc_kernel[(B, n_tiles)](x3, scalar, out2,
                                       N, HC, BLOCK_HC=BLOCK_HC)
        return out


batch_size = 16
num_features = 3


def get_inputs():
    x = torch.randn(batch_size, num_features, 256, 256)
    return [x]


def get_init_inputs():
    return [num_features]

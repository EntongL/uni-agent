import torch
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(
    X_ptr, Out_ptr,
    D1, D2, D3,
    BLOCK_D3: tl.constexpr,
    BLOCK_D2: tl.constexpr,
    BLOCK_D1: tl.constexpr,
):
    # each program handles one d0, a tile of (d2, d3)
    pid_d0 = tl.program_id(0)
    pid_d2 = tl.program_id(1)
    pid_d3 = tl.program_id(2)

    # load a 3D tile: [BLOCK_D1, BLOCK_D2, BLOCK_D3]
    d1_offs = tl.arange(0, BLOCK_D1)
    d2_offs = pid_d2 * BLOCK_D2 + tl.arange(0, BLOCK_D2)
    d3_offs = pid_d3 * BLOCK_D3 + tl.arange(0, BLOCK_D3)

    # X shape: [D0, D1, D2, D3]
    ptr = X_ptr + (pid_d0 * D1 + d1_offs[:, None, None]) * D2 * D3 \
        + d2_offs[None, :, None] * D3 \
        + d3_offs[None, None, :]
    vals = tl.load(ptr)
    result = tl.max(vals, axis=0)  # [BLOCK_D2, BLOCK_D3]
    sig = tl.expit(result)

    out_ptr = Out_ptr + (pid_d0 * D2 + d2_offs[:, None]) * D3 + d3_offs[None, :]
    tl.store(out_ptr, sig)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        D0, D1, D2, D3 = x.shape
        out = torch.empty((D0, 1, D2, D3), device=x.device, dtype=x.dtype)
        BLOCK_D3 = 64
        BLOCK_D2 = 64
        BLOCK_D1 = 128
        grid = (D0, D2 // BLOCK_D2, D3 // BLOCK_D3)
        _max_sigmoid_kernel[grid](x, out, D1, D2, D3,
                                  BLOCK_D3=BLOCK_D3, BLOCK_D2=BLOCK_D2, BLOCK_D1=BLOCK_D1)
        return out

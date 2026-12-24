import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(X, Y,
                    N, C, H, W,
                    H2, W2,
                    PAD,
                    BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_k = tl.program_id(2)

    i0 = pid_k * BLOCK_SIZE
    i_idx = i0 + tl.arange(0, BLOCK_SIZE)
    i_valid = i_idx < H2

    in_i = i_idx - 2
    inside_i = (in_i >= 0) & (in_i < H)

    sn = N - 1 - pid_n
    sc = C - 1 - pid_c
    base = (sn * C + sc) * H * W

    for j0 in tl.range(0, W2, BLOCK_SIZE):
        j_idx = j0 + tl.arange(0, BLOCK_SIZE)
        j_valid = j_idx < W2
        in_j = j_idx - 2
        inside = inside_i[:, None] & (in_j[None, :] >= 0) & (in_j[None, :] < W)

        src = base + in_i[:, None] * W + in_j[None, :]
        safe_src = tl.where(inside, src, 0)

        val = tl.load(X + safe_src)
        val = tl.where(inside, val, PAD)

        store_mask = i_valid[:, None] & j_valid[None, :]
        dst = (pid_n * C + pid_c) * W2 * W2 + i_idx[:, None] * W2 + j_idx[None, :]
        tl.store(Y + dst, val, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        H2, W2 = H + 4, W + 4
        x = x.contiguous()
        y = torch.empty((N, C, H2, W2), dtype=x.dtype, device=x.device)

        BLOCK = 32
        grid = (N, C, triton.cdiv(H2, BLOCK))
        _padflip_kernel[grid](
            x, y,
            N, C, H, W,
            H2, W2,
            self.padding_value,
            BLOCK_SIZE=BLOCK,
        )
        return y


def get_inputs():
    x = torch.randn(16, 1, 256, 256)
    return [x]


def get_init_inputs():
    return [0.0]

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_cos_kernel(
    x_ptr, out_ptr,
    N, M, N_out,
    pad_left, pad_right, pad_val,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_out
    src = offs - pad_left
    valid = (src >= 0) & (src < M)
    x = tl.load(x_ptr + n * M + src, mask=valid & mask, other=0.0)
    val = tl.where(valid, x, pad_val)
    tl.store(out_ptr + n * N_out + offs, tl.cos(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_left = int(padding_size[0])
        self.pad_right = int(padding_size[1])
        self.pad_val = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        N_out = M + self.pad_left + self.pad_right
        out = torch.empty((N, N_out), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        grid = (N, triton.cdiv(N_out, BLOCK_SIZE))
        _pad_cos_kernel[grid](
            x, out, N, M, N_out,
            self.pad_left, self.pad_right, self.pad_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out


if __name__ == "__main__":
    x = torch.randn(16, 256)
    ref = nn.ConstantPad1d((1, 2), 0.0)(x)
    ref = torch.cos(ref)
    got = ModelNew((1, 2), 0.0)(x)
    print("max err", (ref - got).abs().max().item())

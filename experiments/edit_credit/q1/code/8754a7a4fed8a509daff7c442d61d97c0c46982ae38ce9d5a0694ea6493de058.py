import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(
    x_ptr, other_ptr, weight_ptr, out_ptr,
    batch_size, input_size, other_size, out_size,
    BLOCK_BATCH: tl.constexpr,
    BLOCK_INPUT: tl.constexpr,
    BLOCK_OTHER: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    batch_off = pid * BLOCK_BATCH
    b_idx = batch_off + tl.arange(0, BLOCK_BATCH)
    b_mask = b_idx < batch_size

    # x: [BLOCK_BATCH, BLOCK_INPUT]
    x = tl.load(
        x_ptr + b_idx[:, None] * input_size + tl.arange(0, BLOCK_INPUT)[None, :],
        mask=b_mask[:, None], other=0.0,
    )

    # isin: [BLOCK_BATCH, BLOCK_INPUT]
    isin = tl.zeros((BLOCK_BATCH, BLOCK_INPUT), dtype=tl.float32)
    for o_start in range(0, other_size, BLOCK_OTHER):
        o_idx = o_start + tl.arange(0, BLOCK_OTHER)
        o_mask = o_idx < other_size
        other = tl.load(other_ptr + o_idx, mask=o_mask, other=0.0)
        match = (x[:, None, :] == other[None, None, :]).to(tl.float32)
        isin += tl.max(match, axis=2)

    # matmul: isin [BLOCK_BATCH, BLOCK_INPUT] @ weight [BLOCK_INPUT, BLOCK_OUT]
    out = tl.zeros((BLOCK_BATCH, BLOCK_OUT), dtype=tl.float32)
    for k in range(0, input_size):
        w = tl.load(weight_ptr + k * out_size + tl.arange(0, BLOCK_OUT))
        # extract column k from isin
        isk = tl.sum(tl.where(tl.arange(0, BLOCK_INPUT)[None, :] == k, isin, 0.0), axis=1)
        out += isk[:, None] * w[None, :]

    tl.store(
        out_ptr + b_idx[:, None] * out_size + tl.arange(0, BLOCK_OUT)[None, :],
        out,
        mask=b_mask[:, None],
    )


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))
        self.input_size = input_size
        self.other_size = other_size if isinstance(other_size, int) else other_size[0]
        self.out_size = matmul_size[1]

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.out_size), device=x.device, dtype=torch.float32)
        BLOCK_BATCH = 32
        grid = (triton.cdiv(batch_size, BLOCK_BATCH),)
        _isin_matmul_kernel[grid](
            x, self.other, self.matmul_weight, out,
            batch_size, self.input_size, self.other_size, self.out_size,
            BLOCK_BATCH=BLOCK_BATCH,
            BLOCK_INPUT=self.input_size,
            BLOCK_OTHER=self.other_size,
            BLOCK_OUT=self.out_size,
        )
        return out

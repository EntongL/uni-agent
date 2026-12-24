import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool1d_stack_kernel(
    X, OUT,
    batch_size, in_channels, width, output_size,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    # input row pointer for this (batch, channel)
    row_base = X + (pid_b * in_channels + pid_c) * width

    # output index range for this program tile
    o_start = pid_o * BLOCK_W
    o_idx = o_start + tl.arange(0, BLOCK_W)
    o_mask = o_idx < output_size

    # adaptive avg pool1d input index mapping (floor/ceil like torch)
    # in_start = floor(j * width / output_size), in_end = ceil((j+1)*width/output_size)
    in_start = (o_idx.to(tl.int64) * width) // output_size
    in_end = ((o_idx + 1).to(tl.int64) * width + output_size - 1) // output_size

    # accumulate over input window; window size small here (width/output_size)
    # max window = width (when output_size=1). Loop over input elements.
    # We'll iterate input positions and use masks. Use a fixed inner loop bound.
    # Determine max window length.
    # General approach: for each output j sum x[in_start_j : in_end_j]
    # Since windows can vary, loop k over [0, width) and check membership.
    # That is O(output_tile * width). For width=256, BLOCK_W small, fine.

    acc = tl.zeros((BLOCK_W,), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BLOCK_W,), dtype=tl.float32)

    # loop over input positions in chunks
    K_CHUNK: tl.constexpr = 64
    for k0 in range(0, width, K_CHUNK):
        k = k0 + tl.arange(0, K_CHUNK)
        k_mask = k < width
        # membership: in_start[j] <= k < in_end[j]
        # broadcast: o_idx [BLOCK_W,1], k [1,K_CHUNK]
        mem = (k[None, :] >= in_start[:, None]) & (k[None, :] < in_end[:, None])
        mem = mem & k_mask[None, :]
        # load x[b,c,k] for all k
        xv = tl.load(row_base + k, mask=k_mask, other=0.0)  # [K_CHUNK]
        # sum over k where mem
        contrib = tl.sum(tl.where(mem, xv[None, :].to(tl.float32), 0.0), axis=1)
        ccontrib = tl.sum(mem.to(tl.float32), axis=1)
        acc += contrib
        cnt += ccontrib

    res = acc / cnt

    # store to both stack copies: OUT shape (2, batch_size, in_channels, output_size)
    # OUT[0, b, c, o] and OUT[1, b, c, o]
    plane_stride = batch_size * in_channels * output_size
    elem_off = (pid_b * in_channels + pid_c) * output_size + o_idx
    out0 = OUT + elem_off
    out1 = OUT + plane_stride + elem_off
    tl.store(out0, res, mask=o_mask)
    tl.store(out1, res, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x):
        batch_size, C, width = x.shape
        output_size = self.output_size
        x = x.contiguous()
        OUT = torch.empty((2, batch_size, C, output_size), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        grid = (batch_size, C, triton.cdiv(output_size, BLOCK_W))
        _adaptive_avgpool1d_stack_kernel[grid](
            x, OUT,
            batch_size, C, width, output_size,
            BLOCK_W=BLOCK_W,
        )
        return OUT

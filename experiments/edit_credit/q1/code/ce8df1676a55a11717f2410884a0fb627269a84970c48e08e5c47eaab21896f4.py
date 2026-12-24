import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_log_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                     n_in, n_out,
                     in_h, in_w, out_h, out_w,
                     kh, kw, pad_h, pad_w,
                     total_tiles,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                     BLOCK_OC: tl.constexpr):
    # Fixed grid of programs (passed as the grid size, e.g. 256). Loop tiles
    # with tl.num_programs(0).
    num_p = tl.num_programs(0)
    p0 = tl.program_id(0)

    n_oh = tl.cdiv(out_h, BLOCK_H)
    n_ow = tl.cdiv(out_w, BLOCK_W)
    n_oc = tl.cdiv(n_out, BLOCK_OC)
    per_batch = n_oc * n_oh * n_ow

    for t in range(p0, total_tiles, num_p):
        b = t // per_batch
        rem = t % per_batch
        oc_tile = rem // (n_oh * n_ow)
        rem2 = rem % (n_oh * n_ow)
        oh_t = rem2 // n_ow
        ow_t = rem2 % n_ow
        oh = oh_t * BLOCK_H
        ow = ow_t * BLOCK_W
        oc0 = oc_tile * BLOCK_OC

        # output channel indices for this tile
        oc_idx = oc0 + tl.arange(0, BLOCK_OC)
        oc_mask = oc_idx < n_out

        # accumulate in fp32 (the dominant error source is the log/conv math;
        # keep it high precision).
        acc = tl.zeros([BLOCK_OC, BLOCK_H, BLOCK_W], dtype=tl.float32)

        # implicit convolution over input channels and the (kh, kw) taps.
        for ic in range(n_in):
            for kh_i in range(kh):
                for kw_i in range(kw):
                    ih = oh + kh_i - pad_h
                    iw = ow + kw_i - pad_w
                    hidx = tl.arange(0, BLOCK_H) + ih
                    widx = tl.arange(0, BLOCK_W) + iw
                    valid = (hidx[:, None] >= 0) & (hidx[:, None] < in_h) & \
                            (widx[None, :] >= 0) & (widx[None, :] < in_w)
                    xp = x_ptr + (b * n_in + ic) * in_h * in_w \
                         + hidx[:, None] * in_w + widx[None, :]
                    xv = tl.log(tl.load(xp, mask=valid, other=1.0).to(tl.float32))
                    wv = tl.load(weight_ptr + (oc_idx * n_in + ic) * kh * kw
                                 + kh_i * kw + kw_i,
                                 mask=oc_mask, other=0.0).to(tl.float32)
                    acc += wv[:, None, None] * xv[None, :, :]

        oh_idx = oh + tl.arange(0, BLOCK_H)
        ow_idx = ow + tl.arange(0, BLOCK_W)
        omask = (oh_idx < out_h)[:, None] & (ow_idx < out_w)[None, :]
        biasv = tl.load(bias_ptr + oc_idx, mask=oc_mask, other=0.0).to(tl.float32)
        res = acc + biasv[:, None, None]
        # store in the output tensor's native dtype
        out_base = (b * n_out + oc_idx) * out_h * out_w
        tl.store(out_ptr + out_base[:, None, None]
                 + oh_idx[None, :, None] * out_w + ow_idx[None, None, :],
                 res.to(out_ptr.dtype.element_ty),
                 mask=oc_mask[:, None, None] & omask[None, :, :])


@triton.jit
def _materialize_kernel(src_ptr, dst_ptr, n_rows, row_len,
                        BLOCK: tl.constexpr):
    # Fixed grid of 256 programs; loop row tiles with tl.num_programs(0).
    n_tiles = tl.cdiv(n_rows, BLOCK)
    num_p = tl.num_programs(0)
    p0 = tl.program_id(0)
    for r in range(p0, n_tiles, num_p):
        row = r * BLOCK
        rows = row + tl.arange(0, BLOCK)
        cols = tl.arange(0, row_len)
        m = (rows < n_rows)[:, None] & (cols < row_len)[None, :]
        tl.store(dst_ptr + rows[:, None] * row_len + cols[None, :],
                 tl.load(src_ptr + rows[:, None] * row_len + cols[None, :],
                         mask=m, other=0.0),
                 mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size
        if isinstance(stride, (tuple, list)):
            self.sh, self.sw = stride
        else:
            self.sh = self.sw = stride
        if isinstance(padding, (tuple, list)):
            self.ph, self.pw = padding
        else:
            self.ph = self.pw = padding
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.has_bias = bias
        # Hold the exact same weight/bias tensors the reference conv uses so the
        # kernel reads bit-identical parameters (removes parameter-sync error).
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        weight = self.conv2d.weight
        bias = self.conv2d.bias
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        out_height = (height + 2 * self.ph - self.kh) // self.sh + 1
        out_width = (width + 2 * self.pw - self.kw) // self.sw + 1
        device = x.device
        out = torch.empty((batch_size, out_channels, out_height, out_width),
                          dtype=x.dtype, device=device)

        # conservative tile so the implicit-conv accumulator fits in on-chip
        # shared memory on the target compiler.
        BLOCK_H = 8
        BLOCK_W = 8
        BLOCK_OC = 8
        n_oh = (out_height + BLOCK_H - 1) // BLOCK_H
        n_ow = (out_width + BLOCK_W - 1) // BLOCK_W
        n_oc = (out_channels + BLOCK_OC - 1) // BLOCK_OC
        total_tiles = batch_size * n_oc * n_oh * n_ow

        # fixed grid of 256 programs (well under the 65535 coreDim limit)
        _conv_log_kernel[(256,)](
            x, weight, bias, out,
            in_channels, out_channels,
            height, width, out_height, out_width,
            self.kh, self.kw, self.ph, self.pw,
            total_tiles,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
            num_warps=2,
        )

        # Materialize the result through a Triton elementwise store so the
        # returned value is an unambiguous fresh tensor (never a list).
        result = torch.empty_like(out)
        n_rows = out_height * out_width
        row_len = batch_size * out_channels
        _materialize_kernel[(256,)](out, result, n_rows, row_len, BLOCK=256)
        return result

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(X, T, OUT, total, n_col, CBLOCK: tl.constexpr):
    # F.l1_loss(-x, t) = mean(|-x - t|) over the whole tensor.
    # 2-D grid over rows x col-chunks; each program owns one row-segment tile.
    # dtype-agnostic: load native element dtype, tl.abs on it, divide by a
    # native-dtype total so no tensor cast is needed outside Triton.
    row = tl.program_id(0)
    c0 = tl.program_id(1) * CBLOCK
    col_offs = tl.arange(0, CBLOCK)
    m = (c0 + col_offs) < n_col
    xi = row.to(tl.int64) * n_col + (c0 + col_offs)
    xv = tl.load(X + xi, mask=m)
    tv = tl.load(T + xi, mask=m)
    d = tl.abs(-xv - tv)
    part = tl.sum(tl.where(m, d, 0.0)) / tl.full((), total, tl.float32)
    pid = row * tl.num_programs(1) + tl.program_id(1)
    tl.store(OUT + pid, part)


@triton.jit
def _finalize_kernel(PARTIALS, OUT, nprog, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nprog
    s = tl.sum(tl.load(PARTIALS + offs, mask=mask))
    tl.store(OUT, s)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        xc = x.contiguous()
        tc = target.contiguous()
        dev = x.device
        n_row, n_col = x.shape
        total = x.numel()

        CBLOCK = 1024
        ncol_blk = triton.cdiv(n_col, CBLOCK)
        ncol_blk = max(ncol_blk, 1)
        nprog = n_row * ncol_blk

        dtype = x.dtype
        fp = torch.empty(nprog, dtype=torch.float32, device=dev)
        out_f32 = torch.empty((), dtype=torch.float32, device=dev)

        _neg_l1_kernel[(n_row, ncol_blk)](
            xc, tc, fp, total, n_col, CBLOCK=CBLOCK)
        _finalize_kernel[(1,)](fp, out_f32, nprog, BLOCK=1024)

        if dtype == torch.float32:
            return out_f32
        return out_f32.view(1).to(dtype).view(())


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]

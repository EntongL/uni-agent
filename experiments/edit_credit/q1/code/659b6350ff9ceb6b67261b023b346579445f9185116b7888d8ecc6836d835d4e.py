import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_flat_kernel(x_ptr, y_ptr, o_ptr,
                        total_in, out_total,
                        R, rdim, rstride,
                        BLOCK_SIZE: tl.constexpr, IS_FLOAT: tl.constexpr):
    pid = tl.program_id(0)
    out_idx = pid.to(tl.int64)
    if out_idx >= out_total:
        return
    base_out = tl.arange(0, R)
    o_row = out_idx * R + base_out
    r = tl.arange(0, BLOCK_SIZE)
    r_mask = r < rdim
    x_off = (o_row * rstride + rdim * r[:, None]).to(tl.int64)
    mask = r_mask[None, :]
    x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
    y = tl.load(y_ptr + x_off, mask=mask, other=0.0)
    s = x + y
    if IS_FLOAT:
        nanm = tl.isnan(s)
        infm = tl.isinf(s)
        valid = mask & (~nanm) & (~infm) & (s != 0.0)
        cnt = tl.sum(tl.where(mask, 1.0, 0.0), 0)
        cnz = tl.sum(tl.where(valid, 1.0, 0.0), 0)
        csum = tl.sum(tl.where(valid, s, 0.0), 0)
        all_nan = tl.where((cnt > 0) & (cnz == 0), float("nan"), 0.0)
        o = tl.where((cnz > 0), csum, all_nan)
    else:
        valid = mask & (s != 0.0)
        o = tl.sum(tl.where(valid, s, 0.0), 0)
    tl.store(o_ptr + out_idx, o)


@triton.jit
def _nansum_loop_kernel(x_ptr, y_ptr, o_ptr,
                        total_in,
                        R, rdim, rstride,
                        BLOCK_SIZE: tl.constexpr, IS_FLOAT: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    R = tl.arange(0, R)
    r = tl.arange(0, BLOCK_SIZE)
    r_mask = r < rdim
    cnt = tl.sum(tl.where(r_mask, 1.0, 0.0), 0)
    csum = tl.zeros((R,), tl.float32)
    cnz = tl.zeros((R,), tl.float32)
    base = pid.to(tl.int64) * (BLOCK_SIZE * R)
    while base < total_in:
        offs = (base + R * rstride + rdim * r[:, None]).to(tl.int64)
        mask = r_mask[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        s = x + y
        if IS_FLOAT:
            nanm = tl.isnan(s)
            infm = tl.isinf(s)
            valid = mask & (~nanm) & (~infm) & (s != 0.0)
        else:
            valid = mask & (s != 0.0)
        csum += tl.sum(tl.where(valid, s, 0.0), 0)
        cnz += tl.sum(tl.where(valid, 1.0, 0.0), 0)
        base += BLOCK_SIZE * R
    if IS_FLOAT:
        all_nan = tl.where((cnt > 0) & (cnz == 0), float("nan"), 0.0)
        o = tl.where((cnz > 0), csum, all_nan)
    else:
        o = csum
    tl.store(o_ptr + pid, o)


def _nansum_dim_kernel(x, y, out, dim, out_total, total_in, R, rdim, rstride,
                       block_size, is_float):
    if out_total <= 256:
        _nansum_flat_kernel[(out_total,)](
            x, y, out, total_in, out_total, R, rdim, rstride,
            BLOCK_SIZE=block_size, IS_FLOAT=is_float)
    else:
        _nansum_loop_kernel[(256,)](
            x, y, out, total_in, R, rdim, rstride,
            BLOCK_SIZE=block_size, IS_FLOAT=is_float)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        if not x.is_floating_point():
            x = x.float()
            y = y.float()
        dim = self.scalar
        ndim = x.dim()
        if ndim == 0:
            s = torch.add(x, y)
            return torch.full_like(s, float("nan"))
        nd = dim if dim >= 0 else dim + ndim
        if nd < 0 or nd >= ndim:
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                "[-%d, %d], but got %d)" % (ndim, ndim - 1, dim))
        if x.numel() == 0:
            return torch.add(x, y).sum(nd)
        if nd == ndim - 1:
            nblk = x.numel() // x.shape[nd]
            x2 = x.view(nblk, x.shape[nd])
            y2 = y.view(nblk, y.shape[nd])
            out2 = torch.empty(nblk, device=x.device, dtype=x.dtype)
            block_size = max(16, triton.next_power_of_2(x.shape[nd]))
            block_size = min(block_size, 8192)
            _nansum_dim_kernel(x2, y2, out2, nd, nblk, x2.numel(), 1,
                               x2.shape[1], x2.stride(1), block_size,
                               x.is_floating_point())
            return out2.view(x.shape[:nd])
        out_shape = list(x.shape)
        del out_shape[nd]
        out_shape = [s for s in out_shape if s != 0]
        if not out_shape:
            out_shape = [1]
        out_total = 1
        for s in out_shape:
            out_total *= s
        total_in = x.numel()
        if nd == 0:
            R = x.shape[0]
            rdim = x.shape[1]
            rstride = x.stride(1)
        else:
            R = x.shape[nd]
            rdim = x.shape[nd + 1]
            rstride = x.stride(nd + 1)
        out = torch.empty(out_total, device=x.device, dtype=x.dtype)
        block_size = max(16, triton.next_power_of_2(rdim))
        block_size = min(block_size, 8192)
        _nansum_dim_kernel(x, y, out, nd, out_total, total_in, R, rdim, rstride,
                           block_size, x.is_floating_point())
        return out.view(out_shape)

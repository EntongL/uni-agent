import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool_relu_kernel(
    x_ptr,
    out_ptr,
    nB, nC, nH_in, nW_in, nH_out, nW_out,
    BLK_H: tl.constexpr,
    BLK_W: tl.constexpr,
):
    # each program handles one (b, c, oh, ow) output scalar by reducing a
    # 2D input window [ih0:ih1) x [iw0:iw1). Adaptive bounds via floor map.
    pid_bc = tl.program_id(0)
    pid_hw = tl.program_id(1)

    # decompose pid_bc into b, c ; pid_hw into oh, ow
    # grid0 = nB*nC, grid1 = nH_out*nW_out
    c_per_b = nC
    b = pid_bc // c_per_b
    c = pid_bc % c_per_b
    ow = pid_hw % nW_out
    oh = pid_hw // nW_out

    ih0 = (oh * nH_in) // nH_out
    ih1 = ((oh + 1) * nH_in) // nH_out
    iw0 = (ow * nW_in) // nW_out
    iw1 = ((ow + 1) * nW_in) // nW_out

    # input base for (b, c)
    base = x_ptr + (b * nC + c).to(tl.int64) * (nH_in * nW_in)

    hh = ih0 + tl.arange(0, BLK_H)
    ww = iw0 + tl.arange(0, BLK_W)

    h_mask = (hh < ih1) & (hh >= 0) & (hh < nH_in)
    w_mask = (ww < iw1) & (ww >= 0) & (ww < nW_in)
    mask2d = h_mask[:, None] & w_mask[None, :]

    ptrs = base + hh[:, None] * nW_in + ww[None, :]
    vals = tl.load(ptrs, mask=mask2d, other=0.0)

    cnt = tl.sum(tl.where(mask2d, 1.0, 0.0))
    s = tl.sum(vals)
    avg = s / cnt

    r = tl.maximum(avg, 0.0)

    obase = out_ptr + ((b * nC + c).to(tl.int64) * nH_out + oh) * nW_out + ow
    tl.store(obase, r)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        oh, ow = self.oh, self.ow

        out = torch.empty((B, C, oh, ow), device=x.device, dtype=x.dtype)

        # Determine window extent for adaptive mapping; worst case block dims.
        # Adaptive window in H: ceil-ish; use max possible inclusive span.
        # For index i, span = floor((i+1)*H/oh) - floor(i*H/oh).
        # Upper bound block dims by computing max over i via vectorized logic on host.
        def max_span(n_in, n_out):
            if n_out <= 0:
                return 0
            lo = (torch.arange(n_out, device=x.device, dtype=torch.int64) * n_in) // n_out
            hi = ((torch.arange(n_out, device=x.device, dtype=torch.int64) + 1) * n_in) // n_out
            return int((hi - lo).max().item())

        span_h = max_span(H, oh)
        span_w = max_span(W, ow)

        BLK_H = triton.next_power_of_2(max(1, span_h))
        BLK_W = triton.next_power_of_2(max(1, span_w))

        grid = (B * C, oh * ow)
        _adaptive_avgpool_relu_kernel[grid](
            x, out,
            B, C, H, W, oh, ow,
            BLK_H=BLK_H, BLK_W=BLK_W,
        )
        return out

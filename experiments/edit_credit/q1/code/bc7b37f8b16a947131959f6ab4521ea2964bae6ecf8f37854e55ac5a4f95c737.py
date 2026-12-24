import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    src_ptr, dst_ptr,
    H, W, Hs, Ws,
    B, C,
    pt, pb, pl, pr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (C * Hs * Ws)
    rem = pid % (C * Hs * Ws)
    c = rem // (Hs * Ws)
    rem2 = rem % (Hs * Ws)
    hs = rem2 // Ws
    ws = rem2 % Ws

    src_r = (b * C + c) * H * W + hs * W + ws
    src_val = tl.load(src_ptr + src_r)
    # torch.sign semantics: +1 if >0, -1 if <0, 0 if ==0 (exact)
    s = (src_val > 0).to(src_val.dtype) - (src_val < 0).to(src_val.dtype)
    dst_r = ((b * C + c) * Hs + hs) * Ws + ws
    tl.store(dst_ptr + dst_r, s)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pt, pb, pl, pr = self.value
        Hs = H + pt + pb
        Ws = W + pl + pr
        out = torch.empty((B, C, Hs, Ws), dtype=x.dtype, device=x.device)

        # interior block: rows [pt, pt+H), cols [pl, pl+W)
        inner = out[:, :, pt:pt + H, pl:pl + W]
        total = B * C * H * W
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_sign_kernel[grid](x, inner, H, W, Hs, Ws, B, C,
                               pt, pb, pl, pr, BLOCK_SIZE=BLOCK_SIZE)

        # top band rows [0, pt), cols [pl, pl+W)
        if pt > 0:
            tband = out[:, :, 0:pt, pl:pl + W]
            src_t = x[:, :, 0:1, :]
            tot_t = B * C * pt * W
            grid_t = (triton.cdiv(tot_t, BLOCK_SIZE),)
            _pad_sign_kernel[grid_t](src_t, tband, 1, W, Hs, Ws, B, C,
                                     0, 0, 0, 0, BLOCK_SIZE=BLOCK_SIZE)

        # bottom band rows [pt+H, Hs), cols [pl, pl+W)
        if pb > 0:
            bband = out[:, :, pt + H:Hs, pl:pl + W]
            src_b = x[:, :, H - 1:H, :]
            tot_b = B * C * pb * W
            grid_b = (triton.cdiv(tot_b, BLOCK_SIZE),)
            _pad_sign_kernel[grid_b](src_b, bband, 1, W, Hs, Ws, B, C,
                                     0, 0, 0, 0, BLOCK_SIZE=BLOCK_SIZE)

        # left band cols [0, pl), rows [pt, pt+H)
        if pl > 0:
            lband = out[:, :, pt:pt + H, 0:pl]
            src_l = x[:, :, :, 0:1]
            tot_l = B * C * H * pl
            grid_l = (triton.cdiv(tot_l, BLOCK_SIZE),)
            _pad_sign_kernel[grid_l](src_l, lband, H, 1, Hs, Ws, B, C,
                                     0, 0, 0, 0, BLOCK_SIZE=BLOCK_SIZE)

        # right band cols [pl+W, Ws), rows [pt, pt+H)
        if pr > 0:
            rband = out[:, :, pt:pt + H, pl + W:Ws]
            src_r = x[:, :, :, W - 1:W]
            tot_r = B * C * H * pr
            grid_r = (triton.cdiv(tot_r, BLOCK_SIZE),)
            _pad_sign_kernel[grid_r](src_r, rband, H, 1, Hs, Ws, B, C,
                                     0, 0, 0, 0, BLOCK_SIZE=BLOCK_SIZE)

        return out

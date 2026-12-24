import torch
import triton
import triton.language as tl


@triton.jit
def _sin_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sin(x)
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)
    # Compute acos(s) via Newton's method on f(theta) = cos(theta) - s
    # f'(theta) = -sin(theta)
    # Newton: theta_{n+1} = theta_n - f/f' = theta_n + (cos(theta_n) - s) / sin(theta_n)
    # Initial guess: theta_0 = pi/2 (works well for s near 0)
    # For s near 1, acos is near 0; for s near -1, acos is near pi
    # Use a better initial guess based on s
    # acos(s) ~ pi/2 - s for s near 0 (linear approx)
    # Clamp s slightly away from +-1 to avoid sin(theta)=0
    s_safe = tl.minimum(tl.maximum(s, -0.9999999), 0.9999999)
    # Initial guess: pi/2 - s_safe (first-order Taylor of acos around 0)
    theta = 1.5707963267948966 - s_safe
    # Newton iterations
    for _ in tl.static_range(10):
        c = tl.cos(theta)
        sn = tl.sin(theta)
        # Avoid division by zero
        sn_safe = tl.where(tl.abs(sn) < 1e-7, 1e-7, sn)
        theta = theta + (c - s_safe) / sn_safe
    # Final refinement: one more Newton step with original s
    c = tl.cos(theta)
    sn = tl.sin(theta)
    sn_safe = tl.where(tl.abs(sn) < 1e-7, 1e-7, sn)
    theta = theta + (c - s) / sn_safe
    tl.store(out_ptr + offs, theta, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sin_acos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

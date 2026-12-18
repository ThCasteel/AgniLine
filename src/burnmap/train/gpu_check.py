"""Check that the installed PyTorch build can train on the GPU.

Run on a GPU node:

    uv run --locked --group train python -m burnmap.train.gpu_check

The check exits non-zero when:

- CUDA is not available;
- the architecture of device 0 (for example `sm_100`) is missing from
  `torch.cuda.get_arch_list()`, so the installed wheel has no kernels for this GPU;
- a convolution forward and backward pass on `cuda` fails or gives a non-finite gradient.
"""

import sys

import torch


def main() -> int:
    """Return 0 when the installed PyTorch build can train on GPU device 0, else 1."""
    print(f"torch {torch.__version__}, built with CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("FAILED: torch.cuda.is_available() is False")
        return 1

    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    arch_list = torch.cuda.get_arch_list()
    print(f"device 0: {name}, architecture {arch}")
    print(f"architectures in this wheel: {' '.join(arch_list)}")
    if arch not in arch_list:
        print(f"FAILED: {arch} is not in torch.cuda.get_arch_list()")
        return 1

    device = torch.device("cuda", 0)
    conv = torch.nn.Conv2d(6, 8, kernel_size=3, padding=1).to(device)
    x = torch.randn(2, 6, 64, 64, device=device)
    loss = conv(x).square().mean()
    loss.backward()
    torch.cuda.synchronize(device)
    grad = conv.weight.grad
    if grad is None or not bool(torch.isfinite(grad).all()):
        print("FAILED: the convolution gradient is missing or not finite")
        return 1

    print(f"OK: convolution forward and backward on {device}, loss {loss.item():.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Print hardware information without requiring a PyTorch installation."""

import importlib.util
import json
import os
import platform


def main():
    info = {
        "python": platform.python_version(),
        "os": platform.system(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "torch_installed": importlib.util.find_spec("torch") is not None,
    }
    if info["torch_installed"]:
        try:
            import torch

            info["torch_version"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            info["mps_available"] = (
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            )
            info["cuda_devices"] = [
                {
                    "name": torch.cuda.get_device_name(index),
                    "total_vram_gib": round(
                        torch.cuda.get_device_properties(index).total_memory / 1024**3,
                        2,
                    ),
                }
                for index in range(torch.cuda.device_count())
            ]
        except (ImportError, RuntimeError, OSError) as error:
            info["torch_error"] = str(error)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

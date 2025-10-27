# Task 5: C++ Inference Wrapper + Docker + CI

## System Overview

Task 5 closes the production path: it exports the trained Python model as a TorchScript archive and wraps it in a minimal C++ executable using LibTorch. The C++ program reads a binary-encoded camera+LiDAR frame from stdin and writes class mask + anomaly score arrays to stdout, demonstrating the embedded deployment path. Task 5 also provides the `Dockerfile` for a reproducible CUDA training environment and the GitHub Actions `ci.yml` that gates merges on `pytest tests/` passing.

## Files to Implement

### inference/main.cpp

**Responsibilities:**
- Read a fixed-size binary frame from stdin: first a header specifying `H, W, num_lidar_points`, then raw float32 RGB bytes (H×W×3) and raw float32 point cloud bytes (N×4)
- Assemble the 6-channel input tensor using the same fusion logic reflected from `fusion.py` (projection using a hard-coded or config-loaded intrinsic matrix)
- Load the TorchScript model from a path passed as a CLI argument (`argv[1]`)
- Run forward pass and write binary output: uint8 class mask (H×W×1) and float32 anomaly map (H×W×1)
- Exit with code 0 on success, non-zero on any error; print error messages to stderr

**Public Interface:**
```cpp
// Binary stdin protocol (little-endian):
// [4 bytes] int32  H          — image height
// [4 bytes] int32  W          — image width
// [4 bytes] int32  N          — number of LiDAR points
// [H*W*3*4 bytes]  float32[]  — RGB image row-major
// [N*4*4 bytes]    float32[]  — point cloud (x,y,z,intensity) per point

// Binary stdout protocol:
// [H*W*1 bytes]    uint8[]    — class mask (argmax of seg logits)
// [H*W*4 bytes]    float32[]  — anomaly map values

// Usage:
// ./fusionsentinel_infer model.pt < frame.bin > output.bin
```

**Dependencies:**
- LibTorch (C++ API): `torch/torch.h`, `torch/script.h`
- Standard library only (`<iostream>`, `<fstream>`, `<cstdint>`, `<vector>`, `<stdexcept>`)

**Example Usage:**
```bash
# Export model from Python
python -c "
import torch
from fusionsentinel.model import FusionSentinelModel
model = FusionSentinelModel(num_classes=10)
model.eval()
x = torch.randn(1, 6, 384, 384)
traced = torch.jit.trace(model, x)
torch.jit.save(traced, 'model.pt')
"

# Run C++ inference
cat frame.bin | ./inference/build/fusionsentinel_infer model.pt > output.bin
```

---

### inference/CMakeLists.txt

**Responsibilities:**
- Require CMake ≥ 3.20
- Locate LibTorch via `find_package(Torch REQUIRED)` with fallback to `TORCH_PATH` environment variable
- Build single executable target `fusionsentinel_infer` from `main.cpp`
- Link against `${TORCH_LIBRARIES}`; set C++17 standard
- Support cross-platform builds: Linux x86_64, macOS arm64 (Apple Silicon), macOS x86_64

**Public Interface:**
```cmake
cmake_minimum_required(VERSION 3.20)
project(fusionsentinel_infer)

set(CMAKE_CXX_STANDARD 17)

# TORCH_PATH can be set via: cmake .. -DTORCH_PATH=/path/to/libtorch
if(DEFINED ENV{TORCH_PATH})
  list(APPEND CMAKE_PREFIX_PATH $ENV{TORCH_PATH})
endif()
if(TORCH_PATH)
  list(APPEND CMAKE_PREFIX_PATH ${TORCH_PATH})
endif()

find_package(Torch REQUIRED)
add_executable(fusionsentinel_infer main.cpp)
target_link_libraries(fusionsentinel_infer "${TORCH_LIBRARIES}")
```

**Dependencies:**
- CMake ≥ 3.20
- LibTorch shared library (CPU or CUDA build)

---

### Dockerfile

**Responsibilities:**
- Use `pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime` as base for GPU training
- Install Python dependencies from `requirements.txt`
- Set working directory to `/workspace`
- Copy project source into image
- Default CMD runs training: `python -m fusionsentinel.train --config configs/train.yaml`
- Multi-platform: build args for `TARGETPLATFORM` to support linux/amd64 and linux/arm64

**Public Interface:**
```dockerfile
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "-m", "fusionsentinel.train", "--config", "configs/train.yaml"]
```

**Dependencies:**
- `requirements.txt` from Task 1

---

### .github/workflows/ci.yml

**Responsibilities:**
- Trigger on `push` to any branch and on `pull_request` targeting `main`
- Run on `ubuntu-latest` (CPU-only; no GPU runner needed for unit tests)
- Steps: checkout → set up Python 3.11 → install dependencies from `requirements.txt` → run `pytest tests/ -v`
- Fail the workflow if pytest exits non-zero
- Cache pip downloads using `actions/cache` keyed on `requirements.txt` hash

**Public Interface:**
```yaml
name: CI
on:
  push:
  pull_request:
    branches: [main]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - uses: actions/cache@v4
        with:
          path: ~/.cache/pip
          key: pip-${{ hashFiles('requirements.txt') }}
      - run: pip install -r requirements.txt
      - run: pytest tests/ -v
```

**Dependencies:**
- `tests/test_loss.py`, `tests/test_export.py` from Task 4
- `requirements.txt` from Task 1

---

## Dependency Contracts (Read-Only)

### From task-3: fusionsentinel/model.py

```python
class FusionSentinelModel(nn.Module):
    def __init__(self, num_classes=10, backbone_width=1.0, anomaly_head_channels=64): ...
    def forward(self, x: torch.Tensor) -> ModelOutput: ...
    # Must be traceable via torch.jit.trace with a (1, 6, H, W) example input
```

### From task-4: tests/test_export.py (consumed by CI)

```python
# test_torchscript_trace_succeeds
# test_torchscript_save_load
```

### From task-1: requirements.txt

```text
torch>=2.2.0
# ... full list
```

---

## Test Expectations

### Unit Tests — C++ build smoke test (in CI)

The CI workflow does not compile C++ (no LibTorch on Ubuntu runner); C++ correctness is validated by the TorchScript export tests in `test_export.py` which verify the same traced model the C++ code loads.

### Unit Tests — Dockerfile

- [ ] `test_dockerfile_exists`: `Dockerfile` is present at project root
- [ ] `test_dockerfile_has_base_image`: File contains `FROM pytorch/pytorch`
- [ ] `test_dockerfile_copies_requirements`: File contains `COPY requirements.txt`
- [ ] `test_dockerfile_installs_requirements`: File contains `RUN pip install`

### Unit Tests — ci.yml

- [ ] `test_ci_yml_exists`: `.github/workflows/ci.yml` is present
- [ ] `test_ci_yml_valid_yaml`: File parses as valid YAML
- [ ] `test_ci_yml_has_pytest_step`: YAML contains `pytest tests/` in a `run` step
- [ ] `test_ci_yml_triggers_on_push`: `on.push` key is present

### Unit Tests — CMakeLists.txt

- [ ] `test_cmakelists_exists`: `inference/CMakeLists.txt` is present
- [ ] `test_cmakelists_min_version`: File contains `cmake_minimum_required(VERSION 3.20`
- [ ] `test_cmakelists_target`: File contains `add_executable(fusionsentinel_infer`
- [ ] `test_cmakelists_torch_link`: File contains `TORCH_LIBRARIES`

### Unit Tests — main.cpp

- [ ] `test_main_cpp_exists`: `inference/main.cpp` is present
- [ ] `test_main_cpp_includes_torch`: File contains `#include <torch/script.h>`
- [ ] `test_main_cpp_reads_stdin`: File contains `std::cin` or `read(STDIN_FILENO`
- [ ] `test_main_cpp_writes_stdout`: File contains `std::cout`

### Test Data Requirements
- All tests for Task 5 are structural/filesystem checks; no runtime fixtures needed
- The TorchScript integration is covered by `test_export.py` from Task 4

### Mocking Requirements
- No mocks required; all Task 5 tests are static file checks
- CI and Dockerfile tests use plain file-read assertions (open file, grep content)

# Task 1: Environment Setup + Package Scaffold

## System Overview

Task 1 establishes the foundational scaffold for the FusionSentinel Python package. It creates the package namespace, pins all runtime and development dependencies, writes the training configuration defaults, and produces the project README. Every subsequent task imports from the `fusionsentinel` package that is initialized here, making this the root dependency node for the entire project.

## Files to Implement

### requirements.txt

**Responsibilities:**
- Pin all Python runtime dependencies to exact minimum versions matching SPEC
- Include dev/test dependencies (pytest) in the same file for CI simplicity

**Public Interface:**
```text
torch>=2.2.0
torchvision>=0.17.0
open3d>=0.18.0
numpy>=1.26.0
pyyaml>=6.0
wandb>=0.17.0
pytest>=8.0.0
```

**Dependencies:**
- None (plain text file)

**Example Usage:**
```bash
pip install -r requirements.txt
```

---

### fusionsentinel/__init__.py

**Responsibilities:**
- Declare `__version__` for the package
- Re-export top-level public symbols so callers can do `from fusionsentinel import FusionSentinelModel`
- Remain importable with zero side effects (no heavy torch imports at module load time)

**Public Interface:**
```python
__version__: str  # e.g. "0.1.0"
```

**Dependencies:**
- None at import time (lazy imports acceptable)

**Example Usage:**
```python
import fusionsentinel
print(fusionsentinel.__version__)  # "0.1.0"
```

---

### configs/train.yaml

**Responsibilities:**
- Provide all hyperparameter defaults consumed by the training loop CLI
- Include a boolean `use_wandb` flag controlling optional W&B integration
- Specify dataset path placeholders that operators override at runtime

**Public Interface:**
```yaml
# configs/train.yaml — all keys consumed by fusionsentinel/train.py
model:
  num_classes: 10          # number of semantic segmentation classes
  backbone_width: 1.0      # EfficientNet width multiplier
  anomaly_head_channels: 64

training:
  epochs: 50
  batch_size: 8
  learning_rate: 1.0e-4
  weight_decay: 1.0e-5
  consistency_loss_weight: 0.5  # lambda for cross-modal term
  checkpoint_dir: checkpoints/

data:
  train_dir: data/train/
  val_dir: data/val/
  image_size: [384, 384]    # [H, W]
  num_lidar_channels: 3     # depth, intensity, height

logging:
  use_wandb: false
  project_name: fusionsentinel
  run_name: null            # auto-generated if null
```

**Dependencies:**
- None (plain YAML)

---

### README.md

**Responsibilities:**
- Document project purpose, installation, training, evaluation, and inference commands
- Reference ADR documents for architectural decisions
- Include badge placeholders for CI status

**Dependencies:**
- None (plain Markdown)

---

## Dependency Contracts (Read-Only)

None — Task 1 has no upstream task dependencies.

---

## Test Expectations

### Unit Tests

Tests should verify:
- [ ] `test_package_importable`: `import fusionsentinel` succeeds without error
- [ ] `test_version_string`: `fusionsentinel.__version__` is a non-empty string matching pattern `\d+\.\d+\.\d+`
- [ ] `test_config_loads`: `yaml.safe_load(open("configs/train.yaml"))` returns a dict with keys `model`, `training`, `data`, `logging`
- [ ] `test_config_required_keys`: Loaded config contains `training.epochs`, `training.learning_rate`, `model.num_classes`, `logging.use_wandb`
- [ ] `test_config_use_wandb_default_false`: `config["logging"]["use_wandb"]` is `False` by default
- [ ] `test_requirements_file_exists`: `requirements.txt` is present and contains `torch` and `pytest`

### Test Data Requirements
- No fixtures needed; tests operate on the installed package and config files directly
- Config file path resolved relative to project root

### Mocking Requirements
- No mocks needed for Task 1 tests; all assertions are structural/filesystem checks

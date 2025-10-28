import re
import os
import yaml
import pytest


def test_package_importable():
    import fusionsentinel
    assert fusionsentinel is not None


def test_version_string():
    import fusionsentinel
    version = fusionsentinel.__version__
    assert isinstance(version, str)
    assert len(version) > 0
    assert re.match(r'^\d+\.\d+\.\d+$', version), f"Version '{version}' does not match pattern \\d+\\.\\d+\\.\\d+"


def test_config_loads():
    config_path = os.path.join(os.path.dirname(__file__), '../../configs/train.yaml')
    with open(config_path) as f:
        config = yaml.safe_load(f)
    assert isinstance(config, dict)
    assert 'model' in config
    assert 'training' in config
    assert 'data' in config
    assert 'logging' in config


def test_config_required_keys():
    config_path = os.path.join(os.path.dirname(__file__), '../../configs/train.yaml')
    with open(config_path) as f:
        config = yaml.safe_load(f)
    assert 'epochs' in config['training']
    assert 'learning_rate' in config['training']
    assert 'num_classes' in config['model']
    assert 'use_wandb' in config['logging']


def test_config_use_wandb_default_false():
    config_path = os.path.join(os.path.dirname(__file__), '../../configs/train.yaml')
    with open(config_path) as f:
        config = yaml.safe_load(f)
    assert config['logging']['use_wandb'] is False


def test_requirements_file_exists():
    req_path = os.path.join(os.path.dirname(__file__), '../../requirements.txt')
    assert os.path.isfile(req_path)
    with open(req_path) as f:
        content = f.read()
    assert 'torch' in content
    assert 'pytest' in content

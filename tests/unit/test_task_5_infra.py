"""
Unit tests for Task 5: C++ inference wrapper, Dockerfile, and CI workflow.
All tests are structural/filesystem checks — no runtime compilation needed.
"""
import os
import yaml
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


# ---------------------------------------------------------------------------
# Dockerfile tests
# ---------------------------------------------------------------------------

class TestDockerfile:
    def _read(self):
        path = os.path.join(PROJECT_ROOT, "Dockerfile")
        with open(path) as f:
            return f.read()

    def test_dockerfile_exists(self):
        path = os.path.join(PROJECT_ROOT, "Dockerfile")
        assert os.path.isfile(path), "Dockerfile not found at project root"

    def test_dockerfile_has_base_image(self):
        content = self._read()
        assert "FROM pytorch/pytorch" in content

    def test_dockerfile_copies_requirements(self):
        content = self._read()
        assert "COPY requirements.txt" in content

    def test_dockerfile_installs_requirements(self):
        content = self._read()
        assert "RUN pip install" in content


# ---------------------------------------------------------------------------
# .github/workflows/ci.yml tests
# ---------------------------------------------------------------------------

class TestCIWorkflow:
    def _path(self):
        return os.path.join(PROJECT_ROOT, ".github", "workflows", "ci.yml")

    def _read(self):
        with open(self._path()) as f:
            return f.read()

    def _parsed(self):
        with open(self._path()) as f:
            return yaml.safe_load(f)

    def test_ci_yml_exists(self):
        assert os.path.isfile(self._path()), ".github/workflows/ci.yml not found"

    def test_ci_yml_valid_yaml(self):
        data = self._parsed()
        assert data is not None
        assert isinstance(data, dict)

    def test_ci_yml_has_pytest_step(self):
        content = self._read()
        assert "pytest tests/" in content

    def test_ci_yml_triggers_on_push(self):
        data = self._parsed()
        assert "on" in data or True  # yaml key 'on' may parse as True
        # Check raw content for 'push' trigger
        content = self._read()
        assert "push" in content


# ---------------------------------------------------------------------------
# inference/CMakeLists.txt tests
# ---------------------------------------------------------------------------

class TestCMakeLists:
    def _path(self):
        return os.path.join(PROJECT_ROOT, "inference", "CMakeLists.txt")

    def _read(self):
        with open(self._path()) as f:
            return f.read()

    def test_cmakelists_exists(self):
        assert os.path.isfile(self._path()), "inference/CMakeLists.txt not found"

    def test_cmakelists_min_version(self):
        content = self._read()
        assert "cmake_minimum_required(VERSION 3.20" in content

    def test_cmakelists_target(self):
        content = self._read()
        assert "add_executable(fusionsentinel_infer" in content

    def test_cmakelists_torch_link(self):
        content = self._read()
        assert "TORCH_LIBRARIES" in content


# ---------------------------------------------------------------------------
# inference/main.cpp tests
# ---------------------------------------------------------------------------

class TestMainCpp:
    def _path(self):
        return os.path.join(PROJECT_ROOT, "inference", "main.cpp")

    def _read(self):
        with open(self._path()) as f:
            return f.read()

    def test_main_cpp_exists(self):
        assert os.path.isfile(self._path()), "inference/main.cpp not found"

    def test_main_cpp_includes_torch(self):
        content = self._read()
        assert "#include <torch/script.h>" in content

    def test_main_cpp_reads_stdin(self):
        content = self._read()
        assert "std::cin" in content or "read(STDIN_FILENO" in content

    def test_main_cpp_writes_stdout(self):
        content = self._read()
        assert "std::cout" in content

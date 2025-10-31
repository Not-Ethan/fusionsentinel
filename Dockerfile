FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

# Build arg for multi-platform support (linux/amd64, linux/arm64)
ARG TARGETPLATFORM=linux/amd64

WORKDIR /workspace

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

# Default command: run training with the provided config
CMD ["python", "-m", "fusionsentinel.train", "--config", "configs/train.yaml"]

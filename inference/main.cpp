#include <torch/script.h>
#include <torch/torch.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <cstring>

// Binary stdin protocol (little-endian):
// [4 bytes] int32  H          — image height
// [4 bytes] int32  W          — image width
// [4 bytes] int32  N          — number of LiDAR points
// [H*W*3*4 bytes]  float32[]  — RGB image row-major
// [N*4*4 bytes]    float32[]  — point cloud (x,y,z,intensity) per point
//
// Binary stdout protocol:
// [H*W*1 bytes]    uint8[]    — class mask (argmax of seg logits)
// [H*W*4 bytes]    float32[]  — anomaly map values
//
// Usage:
// ./fusionsentinel_infer model.pt < frame.bin > output.bin

static void read_exact(std::istream& in, void* buf, std::size_t n) {
    in.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(n));
    if (static_cast<std::size_t>(in.gcount()) != n) {
        throw std::runtime_error("Unexpected end of input stream");
    }
}

// Hard-coded pinhole intrinsics (can be overridden by env or config in future)
// fx, fy, cx, cy  — typical values for a 384x384 crop
static constexpr float FX = 500.0f;
static constexpr float FY = 500.0f;
static constexpr float CX = 192.0f;
static constexpr float CY = 192.0f;

// Project LiDAR points onto the image plane and fill depth/intensity channels.
// depth_buf and intensity_buf are float arrays of size H*W, initialised to 0.
static void project_lidar(
    const float* points, int N,
    int H, int W,
    float* depth_buf,
    float* intensity_buf)
{
    for (int i = 0; i < N; ++i) {
        float x = points[i * 4 + 0];
        float y = points[i * 4 + 1];
        float z = points[i * 4 + 2];
        float intensity = points[i * 4 + 3];

        if (z <= 0.0f) continue;  // behind camera

        float u_f = FX * (x / z) + CX;
        float v_f = FY * (y / z) + CY;

        int u = static_cast<int>(u_f);
        int v = static_cast<int>(v_f);

        if (u < 0 || u >= W || v < 0 || v >= H) continue;

        int idx = v * W + u;
        // Keep nearest point (smallest z)
        if (depth_buf[idx] == 0.0f || z < depth_buf[idx]) {
            depth_buf[idx] = z;
            intensity_buf[idx] = intensity;
        }
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: fusionsentinel_infer <model.pt>\n";
        return 1;
    }

    const std::string model_path = argv[1];

    // Load TorchScript model
    torch::jit::script::Module model;
    try {
        model = torch::jit::load(model_path);
        model.eval();
    } catch (const c10::Error& e) {
        std::cerr << "Error loading model: " << e.what() << "\n";
        return 1;
    }

    // Read header
    int32_t H, W, N;
    try {
        read_exact(std::cin, &H, sizeof(H));
        read_exact(std::cin, &W, sizeof(W));
        read_exact(std::cin, &N, sizeof(N));
    } catch (const std::exception& e) {
        std::cerr << "Error reading header: " << e.what() << "\n";
        return 1;
    }

    if (H <= 0 || W <= 0 || N < 0) {
        std::cerr << "Invalid frame dimensions: H=" << H << " W=" << W << " N=" << N << "\n";
        return 1;
    }

    // Read RGB image (H*W*3 float32)
    std::vector<float> rgb(static_cast<size_t>(H) * W * 3);
    try {
        read_exact(std::cin, rgb.data(), rgb.size() * sizeof(float));
    } catch (const std::exception& e) {
        std::cerr << "Error reading RGB data: " << e.what() << "\n";
        return 1;
    }

    // Read point cloud (N*4 float32)
    std::vector<float> points(static_cast<size_t>(N) * 4);
    if (N > 0) {
        try {
            read_exact(std::cin, points.data(), points.size() * sizeof(float));
        } catch (const std::exception& e) {
            std::cerr << "Error reading LiDAR data: " << e.what() << "\n";
            return 1;
        }
    }

    // Project LiDAR onto image plane
    std::vector<float> depth_buf(static_cast<size_t>(H) * W, 0.0f);
    std::vector<float> intensity_buf(static_cast<size_t>(H) * W, 0.0f);
    if (N > 0) {
        project_lidar(points.data(), N, H, W, depth_buf.data(), intensity_buf.data());
    }

    // Assemble 6-channel input tensor: [R, G, B, depth, intensity, zeros]
    // Shape: (1, 6, H, W)
    auto options = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor input = torch::zeros({1, 6, H, W}, options);

    auto acc = input.accessor<float, 4>();
    // Fill RGB channels (0,1,2) — input is H*W*3 row-major
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int pix = r * W + c;
            acc[0][0][r][c] = rgb[pix * 3 + 0];
            acc[0][1][r][c] = rgb[pix * 3 + 1];
            acc[0][2][r][c] = rgb[pix * 3 + 2];
            acc[0][3][r][c] = depth_buf[pix];
            acc[0][4][r][c] = intensity_buf[pix];
            // channel 5 stays zero
        }
    }

    // Run inference
    torch::Tensor seg_logits, anomaly_map;
    try {
        torch::NoGradGuard no_grad;
        auto output = model.forward({input});

        // Support both tuple output and IValue dict
        if (output.isTuple()) {
            auto tup = output.toTuple();
            seg_logits = tup->elements()[0].toTensor();   // (1, C, H, W)
            anomaly_map = tup->elements()[1].toTensor();  // (1, 1, H, W)
        } else {
            // Fallback: treat output as seg logits only
            seg_logits = output.toTensor();
            anomaly_map = torch::zeros({1, 1, H, W}, options);
        }
    } catch (const c10::Error& e) {
        std::cerr << "Error during inference: " << e.what() << "\n";
        return 1;
    }

    // Compute class mask: argmax over channel dim -> (1, H, W) -> (H, W)
    torch::Tensor class_mask = seg_logits.argmax(1).squeeze(0).to(torch::kUInt8);  // (H, W)

    // Anomaly map: squeeze to (H, W)
    torch::Tensor anom = anomaly_map.squeeze(0).squeeze(0).to(torch::kFloat32);  // (H, W)

    // Write binary output
    // Ensure contiguous layout
    class_mask = class_mask.contiguous();
    anom = anom.contiguous();

    // [H*W*1 bytes] uint8 class mask
    std::cout.write(
        reinterpret_cast<const char*>(class_mask.data_ptr<uint8_t>()),
        static_cast<std::streamsize>(H) * W * sizeof(uint8_t));

    // [H*W*4 bytes] float32 anomaly map
    std::cout.write(
        reinterpret_cast<const char*>(anom.data_ptr<float>()),
        static_cast<std::streamsize>(H) * W * sizeof(float));

    std::cout.flush();
    return 0;
}

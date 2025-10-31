cmake_minimum_required(VERSION 3.20)
project(fusionsentinel_infer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# TORCH_PATH can be set via environment variable or cmake argument:
#   cmake .. -DTORCH_PATH=/path/to/libtorch
#   TORCH_PATH=/path/to/libtorch cmake ..
if(DEFINED ENV{TORCH_PATH})
  list(APPEND CMAKE_PREFIX_PATH $ENV{TORCH_PATH})
endif()
if(TORCH_PATH)
  list(APPEND CMAKE_PREFIX_PATH ${TORCH_PATH})
endif()

find_package(Torch REQUIRED)

add_executable(fusionsentinel_infer main.cpp)
target_link_libraries(fusionsentinel_infer "${TORCH_LIBRARIES}")
target_compile_features(fusionsentinel_infer PRIVATE cxx_std_17)

# Copy torch shared libraries next to the binary on Linux/macOS so the
# executable can be run without setting LD_LIBRARY_PATH manually.
if(MSVC)
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(TARGET fusionsentinel_infer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${TORCH_DLLS}
      $<TARGET_FILE_DIR:fusionsentinel_infer>)
endif()

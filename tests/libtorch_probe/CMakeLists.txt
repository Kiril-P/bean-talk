# Stand-alone build of the LibTorch probe (slurm/01_libtorch_probe.sbatch).
cmake_minimum_required(VERSION 3.18)
project(libtorch_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -ffp-contract=off")  # the same flags as the simulation
find_package(Torch REQUIRED)
add_executable(libtorch_probe main.cpp)
target_link_libraries(libtorch_probe PRIVATE ${TORCH_LIBRARIES})

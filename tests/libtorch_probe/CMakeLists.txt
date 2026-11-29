# Stand-alone build of the LibTorch probe (slurm/01_libtorch_probe.sbatch).
cmake_minimum_required(VERSION 3.18)
project(libtorch_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -ffp-contract=off")  # the same flags as the simulation
# Run against the libstdc++ of the compiler we built with. On SciTech, EESSI's loader would
# otherwise pick its compat layer's older libstdc++ (GCC 10) and the program fails with
# "GLIBCXX_3.4.32 not found" (LibTorch probe job 40299).
execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.so.6
                OUTPUT_VARIABLE BT_LIBSTDCXX OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(BT_LIBSTDCXX AND IS_ABSOLUTE "${BT_LIBSTDCXX}")
  get_filename_component(BT_LIBSTDCXX_DIR "${BT_LIBSTDCXX}" DIRECTORY)
  list(APPEND CMAKE_BUILD_RPATH "${BT_LIBSTDCXX_DIR}")
endif()

find_package(Torch REQUIRED)
add_executable(libtorch_probe main.cpp)
target_link_libraries(libtorch_probe PRIVATE ${TORCH_LIBRARIES})

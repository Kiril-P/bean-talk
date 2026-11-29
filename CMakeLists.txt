cmake_minimum_required(VERSION 3.18)
project(bean_talk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# docs/IMPLEMENTATION.md section 1: never reorder floating-point maths (determinism).
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -ffp-contract=off")

option(BT_OPENMP "Build with OpenMP" ON)
option(BT_MPI    "Build with MPI"    OFF)
option(BT_TORCH  "Build with LibTorch for night training" OFF)
option(BT_CUDA   "Build the CUDA forward kernel" OFF)
option(BT_NATIVE "Add -march=native (only when compiling on a compute node)" OFF)

# The git short sha and dirty flag, refreshed at every build (run.json, run folder name).
set(BT_GENERATED ${CMAKE_BINARY_DIR}/generated)
add_custom_target(bt_git_info
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${BT_GENERATED}/git_info.hpp
          -P ${CMAKE_SOURCE_DIR}/cmake/git_info.cmake
  BYPRODUCTS ${BT_GENERATED}/git_info.hpp
  COMMENT "Recording the git commit")

# Everything but main(), so the tests link the same code as the simulation.
add_library(bt_core STATIC
  src/core/config.cpp
  src/core/rng.cpp
  src/core/util.cpp
  src/world/setup.cpp
  src/world/sim.cpp
  src/agents/beans.cpp
  src/agents/predators.cpp
  src/comm/hearing.cpp
  src/nn/net.cpp
  src/io/output.cpp
)
add_dependencies(bt_core bt_git_info)
target_include_directories(bt_core PUBLIC src third_party ${BT_GENERATED})

if(BT_TORCH)
  find_package(Torch REQUIRED)
  # src/nn/train_torch.cpp (LibTorch PPO) is added here once it is written (milestone M2).
  message(FATAL_ERROR "BT_TORCH=ON: src/nn/train_torch.cpp is not written yet")
else()
  target_sources(bt_core PRIVATE src/nn/train_none.cpp)
endif()

add_executable(bean_talk src/main.cpp)
target_link_libraries(bean_talk PRIVATE bt_core)

if(BT_OPENMP)
  find_package(OpenMP REQUIRED)
  target_link_libraries(bt_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(bt_core PUBLIC BT_OPENMP)
endif()
if(BT_MPI)
  find_package(MPI REQUIRED)
  target_link_libraries(bt_core PUBLIC MPI::MPI_CXX)
  target_compile_definitions(bt_core PUBLIC BT_MPI)
endif()
if(BT_NATIVE)
  target_compile_options(bt_core PUBLIC -march=native)
endif()
if(BT_CUDA)
  enable_language(CUDA)
  target_compile_definitions(bt_core PUBLIC BT_CUDA)
endif()

# Tests (docs/IMPLEMENTATION.md section 22): ctest --test-dir build
enable_testing()
find_package(Python3 COMPONENTS Interpreter)

add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE bt_core)
add_test(NAME core COMMAND test_core)

add_executable(test_forward tests/test_forward.cpp)
target_link_libraries(test_forward PRIVATE bt_core)
add_test(NAME T4_forward COMMAND test_forward ${CMAKE_SOURCE_DIR}/tests/vectors/forward.txt)

add_executable(test_world tests/test_world.cpp)
target_link_libraries(test_world PRIVATE bt_core)
add_test(NAME world COMMAND test_world WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

if(Python3_Interpreter_FOUND)
  add_test(NAME T1_config
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/t1_config.py $<TARGET_FILE:bean_talk>
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME config_parsing
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/config_parsing.py $<TARGET_FILE:bean_talk>
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME T7_balance
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/t7_balance.py
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME repeatable
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/repeatable.py $<TARGET_FILE:bean_talk>
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

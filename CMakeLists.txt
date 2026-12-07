cmake_minimum_required(VERSION 3.18)
project(bean_talk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# docs/IMPLEMENTATION.md section 1: never reorder floating-point maths (determinism).
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -ffp-contract=off")

# Run against the libstdc++ of the compiler we built with. On SciTech, EESSI's loader would
# otherwise pick its compat layer's older libstdc++ (GCC 10) and the program fails with
# "GLIBCXX_3.4.32 not found" (LibTorch probe job 40299).
execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.so.6
                OUTPUT_VARIABLE BT_LIBSTDCXX OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(BT_LIBSTDCXX AND IS_ABSOLUTE "${BT_LIBSTDCXX}")
  get_filename_component(BT_LIBSTDCXX_DIR "${BT_LIBSTDCXX}" DIRECTORY)
  list(APPEND CMAKE_BUILD_RPATH "${BT_LIBSTDCXX_DIR}")
endif()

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
  src/mpi/comm.cpp
)
add_dependencies(bt_core bt_git_info)
target_include_directories(bt_core PUBLIC src third_party ${BT_GENERATED})

if(BT_TORCH)
  find_package(Torch REQUIRED)
  target_sources(bt_core PRIVATE src/nn/train_torch.cpp)
  target_link_libraries(bt_core PUBLIC ${TORCH_LIBRARIES})
  target_compile_options(bt_core PUBLIC ${TORCH_CXX_FLAGS})
  target_compile_definitions(bt_core PUBLIC BT_TORCH)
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
# Every test runs with LibTorch's plain kernels, which the trainer requires (test T5).
set(BT_TEST_ENV "ATEN_CPU_CAPABILITY=default;OMP_NUM_THREADS=1")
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

if(BT_TORCH)
  find_package(ZLIB REQUIRED)
  add_executable(natural_study analysis/natural_study.cpp)
  target_link_libraries(natural_study PRIVATE bt_core ZLIB::ZLIB)
  add_executable(test_midday_trainer tests/test_midday_trainer.cpp)
  target_link_libraries(test_midday_trainer PRIVATE bt_core)
  add_test(NAME midday_trainer COMMAND test_midday_trainer WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_executable(test_multi tests/test_multi.cpp)
  target_link_libraries(test_multi PRIVATE bt_core)
  add_test(NAME multi_rollout COMMAND test_multi WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

  add_executable(first_night analysis/first_night.cpp)
  target_link_libraries(first_night PRIVATE bt_core)

  add_executable(info_value analysis/info_value.cpp)
  target_link_libraries(info_value PRIVATE bt_core)

  add_executable(communication_trial analysis/communication_trial.cpp)
  target_link_libraries(communication_trial PRIVATE bt_core)

  if(Python3_Interpreter_FOUND)
    add_test(NAME communication_trial
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/communication_trial.py $<TARGET_FILE:communication_trial>
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  endif()

  add_executable(test_train tests/test_train.cpp)
  target_link_libraries(test_train PRIVATE bt_core)
  add_test(NAME T6_training COMMAND test_train ${CMAKE_SOURCE_DIR}/tests/vectors/ppo_night.txt
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_executable(test_chunk tests/test_chunk.cpp)
  target_link_libraries(test_chunk PRIVATE bt_core)
  add_test(NAME T5_chunks COMMAND test_chunk WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_executable(test_instinct tests/test_instinct.cpp)
  target_link_libraries(test_instinct PRIVATE bt_core)
  add_test(NAME T8_instinct COMMAND test_instinct WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_executable(bench_train tests/bench_train.cpp)  # not a test: night-training timing
  target_link_libraries(bench_train PRIVATE bt_core)
endif()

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
  add_test(NAME paired_outcomes
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/paired_outcomes.py
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME comm_analysis
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/comm_analysis.py
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME science_jobs
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/science_jobs.py $<TARGET_FILE:bean_talk>
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  add_test(NAME repeatable
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/repeatable.py $<TARGET_FILE:bean_talk>
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

get_property(bt_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${bt_tests} PROPERTIES ENVIRONMENT "${BT_TEST_ENV}")

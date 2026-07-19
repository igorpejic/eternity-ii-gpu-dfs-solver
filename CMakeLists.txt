# SPDX-License-Identifier: GPL-3.0-only

cmake_minimum_required(VERSION 3.24)
project(eternity_ii_hybrid_solver LANGUAGES CXX)

find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(E2_NATIVE_OPTIMIZATIONS "Tune host code for the build machine" ON)

function(e2_host_options target optimization)
    target_compile_options(${target} PRIVATE
        ${optimization} -Wall -Wextra -Wpedantic)
    if(E2_NATIVE_OPTIMIZATIONS)
        target_compile_options(${target} PRIVATE -march=native)
    endif()
endfunction()

# This is the Blackwood-derived host engine that produced the included 464.
add_executable(e2_cpu_solver src/cpu_solver.cpp)
target_link_libraries(e2_cpu_solver PRIVATE Threads::Threads)
e2_host_options(e2_cpu_solver -O3)

# Shared host implementation for CUDA table construction, result verification,
# and the exact/adaptive CPU tail.
add_library(e2_core STATIC src/core.cpp src/hybrid_tail.cpp)
target_include_directories(e2_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
e2_host_options(e2_core -O3)

add_executable(e2_verify_board src/verify_board.cpp)
target_link_libraries(e2_verify_board PRIVATE e2_core)
e2_host_options(e2_verify_board -O2)

add_executable(e2_tail_bench src/tail_bench.cpp)
target_link_libraries(e2_tail_bench PRIVATE e2_core)
e2_host_options(e2_tail_bench -O3)

add_executable(e2_core_tests tests/core_tests.cpp)
target_link_libraries(e2_core_tests PRIVATE e2_core)
e2_host_options(e2_core_tests -O2)

# CUDA is optional so the verifier and CPU finder remain buildable on a normal
# development machine. Configure on a CUDA host to get e2_gpu_solver too.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    add_executable(e2_gpu_solver src/gpu_solver.cu)
    target_link_libraries(e2_gpu_solver PRIVATE e2_core Threads::Threads)
    set_target_properties(e2_gpu_solver PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF)
    target_compile_options(e2_gpu_solver PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;--use_fast_math>)
else()
    message(STATUS "CUDA compiler not found; building the CPU solver and verifier")
endif()

enable_testing()
add_test(NAME core_tables_and_tail
    COMMAND e2_core_tests
        ${CMAKE_CURRENT_SOURCE_DIR}/data/256pieces.txt
        ${CMAKE_CURRENT_SOURCE_DIR}/data/hints.txt
        ${CMAKE_CURRENT_SOURCE_DIR}/data/hints_center.txt
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/clued_463.txt)
add_test(NAME included_464_verifies
    COMMAND e2_verify_board
        ${CMAKE_CURRENT_SOURCE_DIR}/data/256pieces.txt
        ${CMAKE_CURRENT_SOURCE_DIR}/data/hints.txt
        ${CMAKE_CURRENT_SOURCE_DIR}/result/board_464_1784481819_t57.txt
        464)

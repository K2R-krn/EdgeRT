cmake_minimum_required(VERSION 3.20)
project(EdgeRT VERSION 0.1.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(EDGERT_BUILD_TESTS  "Build unit tests (GoogleTest)"          ON)
option(EDGERT_BUILD_BENCH  "Build benchmarks (Google Benchmark)"    ON)
option(EDGERT_BUILD_TOOLS  "Build the edgert_run command-line tool" ON)
option(EDGERT_NATIVE       "Tune for the build machine's CPU (-mcpu/-march=native)" OFF)
option(EDGERT_SANITIZE     "Build with AddressSanitizer + UBSan"    OFF)
option(EDGERT_DISABLE_NEON "Force the portable scalar kernels even on ARM" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CheckCXXCompilerFlag)

# Warnings are errors: a runtime that touches raw memory cannot afford sloppy code.
set(EDGERT_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion -Werror)

# ---------------------------------------------------------------------------
# CPU feature flags
# ---------------------------------------------------------------------------
set(EDGERT_ARCH_FLAGS "")
if(EDGERT_NATIVE)
  check_cxx_compiler_flag("-mcpu=native" HAS_MCPU_NATIVE)
  check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
  if(HAS_MCPU_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    list(APPEND EDGERT_ARCH_FLAGS -mcpu=native)
  elseif(HAS_MARCH_NATIVE)
    list(APPEND EDGERT_ARCH_FLAGS -march=native)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64" AND NOT APPLE)
  # Linux/Android ARM64: ask for the ARMv8.2 dot-product extension (SDOT) explicitly.
  # Apple Silicon compilers enable it by default.
  check_cxx_compiler_flag("-march=armv8.2-a+dotprod" HAS_DOTPROD_FLAG)
  if(HAS_DOTPROD_FLAG)
    list(APPEND EDGERT_ARCH_FLAGS -march=armv8.2-a+dotprod)
  endif()
endif()

if(EDGERT_SANITIZE)
  set(EDGERT_SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
endif()

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
file(GLOB_RECURSE EDGERT_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
add_library(edgert ${EDGERT_SOURCES})
target_include_directories(edgert PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(edgert PRIVATE ${EDGERT_WARNINGS})
target_compile_options(edgert PUBLIC ${EDGERT_ARCH_FLAGS} ${EDGERT_SAN_FLAGS})
target_link_options(edgert PUBLIC ${EDGERT_SAN_FLAGS})
if(EDGERT_DISABLE_NEON)
  target_compile_definitions(edgert PUBLIC EDGERT_DISABLE_NEON=1)
endif()
find_package(Threads REQUIRED)
target_link_libraries(edgert PUBLIC Threads::Threads)

# ---------------------------------------------------------------------------
# Tools, tests, benchmarks
# ---------------------------------------------------------------------------
if(EDGERT_BUILD_TOOLS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/edgert_run.cpp)
  add_executable(edgert_run tools/edgert_run.cpp)
  target_link_libraries(edgert_run PRIVATE edgert)
  target_compile_options(edgert_run PRIVATE ${EDGERT_WARNINGS})
endif()

if(EDGERT_BUILD_TESTS OR EDGERT_BUILD_BENCH)
  include(FetchContent)
endif()

if(EDGERT_BUILD_TESTS)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_subdirectory(tests)
endif()

if(EDGERT_BUILD_BENCH AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt)
  FetchContent_Declare(benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)
  add_subdirectory(bench)
endif()

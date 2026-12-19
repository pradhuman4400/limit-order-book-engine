cmake_minimum_required(VERSION 3.20)
project(lob_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(lob INTERFACE)
target_include_directories(lob INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(lob INTERFACE Threads::Threads)

if(MSVC)
    target_compile_options(lob INTERFACE /W4 /O2 /arch:AVX2)
else()
    target_compile_options(lob INTERFACE -Wall -Wextra -Wpedantic)
endif()

add_executable(lob_tests tests/test_lob.cpp)
target_link_libraries(lob_tests PRIVATE lob)

add_executable(lob_bench src/bench.cpp)
target_link_libraries(lob_bench PRIVATE lob)
if(NOT MSVC)
    target_compile_options(lob_bench PRIVATE -O3 -march=native -DNDEBUG)
endif()

add_executable(lob_replay src/replay_cli.cpp)
target_link_libraries(lob_replay PRIVATE lob)
if(NOT MSVC)
    target_compile_options(lob_replay PRIVATE -O3 -march=native -DNDEBUG)
endif()

enable_testing()
add_test(NAME lob_unit_and_diff_tests COMMAND lob_tests)

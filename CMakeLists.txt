cmake_minimum_required(VERSION 3.20)
project(DoolittleFactorisation LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(lu STATIC src/matrix.cpp src/lu.cpp)
target_include_directories(lu PUBLIC include)
target_compile_options(lu PRIVATE -Wall -Wextra)

add_executable(sequential src/sequential.cpp)
target_link_libraries(sequential PRIVATE lu)
target_compile_options(sequential PRIVATE -Wall -Wextra)

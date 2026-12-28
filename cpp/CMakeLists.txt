cmake_minimum_required(VERSION 3.20)
project(DoolittleFactorisation LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(lu STATIC src/cli.cpp src/matrix.cpp src/lu.cpp)
target_include_directories(lu PUBLIC include)
target_compile_options(lu PRIVATE -Wall -Wextra)

add_executable(sequential src/sequential.cpp)
target_link_libraries(sequential PRIVATE lu)
target_compile_options(sequential PRIVATE -Wall -Wextra)

find_package(Threads REQUIRED)
target_sources(lu PRIVATE src/threads.cpp)
target_link_libraries(lu PUBLIC Threads::Threads)
add_executable(threads src/threads_main.cpp)
target_link_libraries(threads PRIVATE lu)
target_compile_options(threads PRIVATE -Wall -Wextra)

target_sources(lu PRIVATE src/processes.cpp)
add_executable(processes src/processes_main.cpp)
target_link_libraries(processes PRIVATE lu)
target_compile_options(processes PRIVATE -Wall -Wextra)

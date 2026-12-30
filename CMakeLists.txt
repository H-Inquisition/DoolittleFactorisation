cmake_minimum_required(VERSION 3.20)
project(DoolittleFactorisation LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

add_compile_options(-Wall -Wextra)

add_library(lu STATIC
    src/cli.cpp
    src/matrix.cpp
    src/lu.cpp
    src/threads.cpp
    src/processes.cpp
)
target_include_directories(lu PUBLIC include)
target_link_libraries(lu PUBLIC Threads::Threads)

add_library(lu_mpi STATIC src/lu_mpi.cpp)
target_include_directories(lu_mpi PUBLIC include)
target_link_libraries(lu_mpi PUBLIC MPI::MPI_CXX)

foreach(method IN ITEMS sequential threads processes mpi)
    add_executable(${method} apps/${method}_main.cpp)
    target_link_libraries(${method} PRIVATE lu)
endforeach()
target_link_libraries(mpi PRIVATE lu_mpi)

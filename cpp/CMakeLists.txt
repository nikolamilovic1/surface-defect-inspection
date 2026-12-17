cmake_minimum_required(VERSION 3.16)
project(measure_defects LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(measure_defects measure_defects.cpp)
target_include_directories(measure_defects PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(measure_defects PRIVATE ${OpenCV_LIBS})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(measure_defects PRIVATE -Wall -Wextra)
endif()

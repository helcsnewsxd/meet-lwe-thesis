cmake_minimum_required(VERSION 3.14)

project(lweApps LANGUAGES CXX)

include(../cmake/project-is-top-level.cmake)
include(../cmake/folders.cmake)

# ---- Dependencies ----

if(PROJECT_IS_TOP_LEVEL)
  find_package(lwe REQUIRED)
endif()

# ---- Executables ----

add_executable(lwe_attack lwe_attack.cpp)
target_link_libraries(lwe_attack PRIVATE lwe::lwe)
target_compile_features(lwe_attack PRIVATE cxx_std_20)

# ---- End-of-file commands ----

add_folders(Apps)

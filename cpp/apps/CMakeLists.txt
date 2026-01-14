cmake_minimum_required(VERSION 3.14)

project(lweApps LANGUAGES CXX)

include(../cmake/project-is-top-level.cmake)
include(../cmake/folders.cmake)

# ---- Dependencies ----

if(PROJECT_IS_TOP_LEVEL)
  find_package(lwe REQUIRED)
endif()

# ---- Executables ----

add_executable(odlyzko odlyzko.cpp)
target_link_libraries(odlyzko PRIVATE lwe::lwe)
target_compile_features(odlyzko PRIVATE cxx_std_23)

add_executable(howgrave_graham howgrave_graham.cpp)
target_link_libraries(howgrave_graham PRIVATE lwe::lwe)
target_compile_features(howgrave_graham PRIVATE cxx_std_23)

add_executable(meet_lwe meet_lwe.cpp)
target_link_libraries(meet_lwe PRIVATE lwe::lwe)
target_compile_features(meet_lwe PRIVATE cxx_std_23)

# ---- End-of-file commands ----

add_folders(Apps)

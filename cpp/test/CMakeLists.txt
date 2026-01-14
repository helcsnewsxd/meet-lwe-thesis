cmake_minimum_required(VERSION 3.14)

project(lweTests LANGUAGES CXX)

include(../cmake/project-is-top-level.cmake)
include(../cmake/folders.cmake)

# ---- Dependencies ----

if(PROJECT_IS_TOP_LEVEL)
  find_package(lwe REQUIRED)
  enable_testing()
endif()

find_package(Catch2 REQUIRED)
include(Catch)

# ---- Tests ----

add_executable(binomial_test source/binomial_test.cpp)
target_link_libraries(
    binomial_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(binomial_test PRIVATE cxx_std_23)
catch_discover_tests(binomial_test)

add_executable(dict_test source/dict_test.cpp)
target_link_libraries(
    dict_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(dict_test PRIVATE cxx_std_23)
catch_discover_tests(dict_test)

add_executable(binary_test source/binary_test.cpp)
target_link_libraries(
    binary_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(binary_test PRIVATE cxx_std_23)
catch_discover_tests(binary_test)

add_executable(ternary_test source/ternary_test.cpp)
target_link_libraries(
    ternary_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(ternary_test PRIVATE cxx_std_23)
catch_discover_tests(ternary_test)

add_executable(hash_test source/hash_test.cpp)
target_link_libraries(
    hash_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(hash_test PRIVATE cxx_std_23)
catch_discover_tests(hash_test)

add_executable(matrix_test source/matrix_test.cpp)
target_link_libraries(
    matrix_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(matrix_test PRIVATE cxx_std_23)
catch_discover_tests(matrix_test)

add_executable(odlyzko_test source/odlyzko_test.cpp)
target_link_libraries(
    odlyzko_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(odlyzko_test PRIVATE cxx_std_23)
catch_discover_tests(odlyzko_test)

add_executable(howgrave_graham_test source/howgrave_graham_test.cpp)
target_link_libraries(
    howgrave_graham_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(howgrave_graham_test PRIVATE cxx_std_23)
catch_discover_tests(howgrave_graham_test)

add_executable(meet_lwe_test source/meet_lwe_test.cpp)
target_link_libraries(
    meet_lwe_test PRIVATE
    lwe::lwe
    Catch2::Catch2WithMain
)
target_compile_features(meet_lwe_test PRIVATE cxx_std_23)
catch_discover_tests(meet_lwe_test)

# ---- End-of-file commands ----

add_folders(Test)

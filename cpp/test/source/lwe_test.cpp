#include <string>

#include "lwe/lwe.hpp"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("Name is lwe", "[library]")
{
  auto const exported = exported_class {};
  REQUIRE(std::string("lwe") == exported.name());
}

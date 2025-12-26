#include <iostream>

#include "lwe/lwe.hpp"

#include "lwe/odlyzko_attack.hpp"

int main(int argc, char* argv[])
{
  auto const lib = exported_class {};
  std::cout << "LWE Attack Tool - " << lib.name() << " library\n";

  // Ejemplo de uso
  lwe::OdlyzkoAttack attack(10, 97);
  attack.run();

  return 0;
}

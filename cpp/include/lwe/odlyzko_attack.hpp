#pragma once

#include "lwe/lwe_export.hpp"

namespace lwe {

class LWE_EXPORT OdlyzkoAttack {
public:
  OdlyzkoAttack(int dimension, int modulus);
  
  // TODO: Implementar métodos del ataque
  void run();
  
private:
  int dimension_;
  int modulus_;
};

} // namespace lwe

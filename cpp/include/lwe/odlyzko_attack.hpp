#pragma once

#include <Eigen/Dense>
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
  Eigen::MatrixXd matrix_;
};

} // namespace lwe

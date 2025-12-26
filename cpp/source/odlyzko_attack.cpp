#include "lwe/odlyzko_attack.hpp"
#include <fmt/core.h>

namespace lwe {

OdlyzkoAttack::OdlyzkoAttack(int dimension, int modulus)
    : dimension_(dimension), modulus_(modulus)
{
  // Inicializar matriz
  matrix_ = Eigen::MatrixXd::Zero(dimension, dimension);
  fmt::print("Odlyzko attack initialized: dim={}, mod={}\n", dimension, modulus);
}

void OdlyzkoAttack::run()
{
  fmt::print("Running Odlyzko's MitM attack...\n");
  // TODO: Implementar el algoritmo
}

} // namespace lwe

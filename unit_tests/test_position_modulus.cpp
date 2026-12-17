#include <limits>
#include "mymath.h"
#include "verify.h"

int main()
{
  // Subtracting the floor rounds this fraction up to exactly one.
  const HBTReal tiny = std::numeric_limits<HBTReal>::epsilon() / 8;
  verify(position_modulus(-tiny, 1) == 0);
  verify(position_modulus(-0.25, 1) == 0.75);
  verify(position_modulus(1, 1) == 0);
  return 0;
}

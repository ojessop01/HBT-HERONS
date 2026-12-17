#include <climits>
#include "mymath.h"
#include "verify.h"

int main()
{
  for (int k = 1; k <= 20; k++)
  {
    auto f = ClosestFactors(k * k * k, 3);
    verify(f.size() == 3 && f[0] == k && f[1] == k && f[2] == k);
  }
  for (int k = 1; k <= 30; k++)
  {
    auto f = ClosestFactors(k * k, 2);
    verify(f.size() == 2 && f[0] == k && f[1] == k);
  }
  for (int n = 1; n <= 500; n++)
  {
    auto f = ClosestFactors(n, 3);
    verify(f.size() == 3 && f[0] >= 1 && f[1] >= 1 && f[2] >= 1 && f[0] * f[1] * f[2] == n);
  }
  verify(ClosestFactors(INT_MAX, 1)[0] == INT_MAX);
  return 0;
}

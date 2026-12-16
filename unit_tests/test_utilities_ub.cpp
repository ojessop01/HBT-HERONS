#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "config_parser.h"
#include "halo.h"
#include "hash.h"
#include "linkedlist_base.h"
#include "mymath.h"
#include "particle_exchanger.h"
#include "subhalo.h"
#include "verify.h"

struct VecPositionData : public PositionData_t
{
  std::vector<HBTxyz> Pos;
  const HBTxyz &operator[](HBTInt i) const override
  {
    return Pos[i];
  }
  size_t size() const override
  {
    return Pos.size();
  }
};

struct SimpleKeyList : public KeyList_t<HBTInt, HBTInt>
{
  std::vector<HBTInt> Keys;
  HBTInt GetKey(const HBTInt i) const override
  {
    return Keys[i];
  }
  HBTInt GetIndex(const HBTInt i) const override
  {
    return i;
  }
  HBTInt size() const override
  {
    return Keys.size();
  }
};

static void test_linkedlist()
{
  // Empty non-periodic linked list should not crash
  VecPositionData empty_data;
  LinkedlistBase_t ll_empty(4, &empty_data, 0., false);
  LocatedParticleCollector_t empty_collector;
  ll_empty.SearchSphere(1.0, {0., 0., 0.}, empty_collector);
  verify(empty_collector.Founds.empty());

  // Non-periodic bounding box: z coordinate distinct from x and y (regression for particles[0][j])
  VecPositionData data;
  data.Pos = {
    {1.0, 2.0, 100.0},
    {1.5, 2.5, 100.5},
    {1.1, 2.1, 101.0},
  };
  LinkedlistBase_t ll(4, &data, 0., false);
  LocatedParticleCollector_t col;
  ll.SearchSphere(0.9, {1.0, 2.0, 100.0}, col);
  verify(col.Founds.size() == 2);

  // Periodic search uses LinkedlistBase_t::BoxSize, not HBTConfig.BoxSize, and does not double-count cells
  HBTConfig.BoxSize = 1000.0;
  HBTConfig.BoxHalf = 500.0;
  VecPositionData pdata;
  pdata.Pos = {
    {0.2, 5.0, 5.0},
    {9.8, 5.0, 5.0},
  };
  LinkedlistBase_t pll(4, &pdata, 10.0, true);
  LocatedParticleCollector_t pcol;
  pll.SearchSphere(0.5, {0.0, 5.0, 5.0}, pcol);
  verify(pcol.Founds.size() == 2);

  // Search radius larger than BoxSize/2 should still collect each particle at most once
  LocatedParticleCollector_t full_col;
  pll.SearchSphere(8.0, {5.0, 5.0, 5.0}, full_col);
  verify(full_col.Founds.size() == 2);
}

static void test_swap_and_glob()
{
  uint64_t val = 0x0102030405060708ULL;
  swap_Nbyte(&val, 1, sizeof(val));
  verify(val == 0x0807060504030201ULL);

  char pattern[] = "/nonexistent_hbt_herons_test_dir_12345/*";
  verify(count_pattern_files(pattern) == 0);
}

static void test_invalid_pid_exception()
{
  InvalidPIdException_t ex(123456);
  const char *msg = ex.what();
  verify(msg != nullptr);
  verify(std::string(msg).find("123456") != std::string::npos);
}

static void test_comp_id_and_order()
{
  OrderedParticle_t valid1, valid2, null1, null2;
  valid1.Id = 10;
  valid1.Order = 1;
  valid2.Id = 20;
  valid2.Order = 2;
  null1.Id = SpecialConst::NullParticleId;
  null1.Order = 0;
  null2.Id = SpecialConst::NullParticleId;
  null2.Order = 5;

  verify(ParticleExchangeComp::CompIdAndOrder(valid1, valid2));
  verify(!ParticleExchangeComp::CompIdAndOrder(valid2, valid1));
  verify(ParticleExchangeComp::CompIdAndOrder(valid1, null1));
  verify(!ParticleExchangeComp::CompIdAndOrder(null1, valid1));
  verify(!ParticleExchangeComp::CompIdAndOrder(null1, null2));
  verify(!ParticleExchangeComp::CompIdAndOrder(null2, null1));
}

static void test_index_tables()
{
  // Empty and 1-element MappedIndexTable_t
  SimpleKeyList kl;
  MappedIndexTable_t<HBTInt, HBTInt> mapped;
  mapped.Fill(kl);
  verify(mapped.GetIndex(42) == SpecialConst::NullParticleId);

  kl.Keys = {77};
  mapped.Fill(kl);
  verify(mapped.GetIndex(77) == 0);
  verify(mapped.GetIndex(78) == SpecialConst::NullParticleId);
  verify(mapped.GetIndex(-1) == SpecialConst::NullParticleId);

  // FlatIndexTable_t with large positive key offset
  SimpleKeyList fkl;
  fkl.Keys = {1000010, 1000000, 1000005};
  FlatIndexTable_t<HBTInt, HBTInt> flat;
  flat.Fill(fkl);
  verify(flat.GetIndex(1000000) == 1);
  verify(flat.GetIndex(1000005) == 2);
  verify(flat.GetIndex(1000010) == 0);
  verify(flat.GetIndex(1000001) == SpecialConst::NullParticleId);
  verify(flat.GetIndex(0) == SpecialConst::NullParticleId);
}

static void test_kick_null_particles()
{
#ifndef DM_ONLY
  Halo_t h;
  h.Particles.resize(4);
  h.Particles[0].Id = 1;
  h.Particles[1].Id = SpecialConst::NullParticleId;
  h.Particles[2].Id = 3;
  h.Particles[3].Id = SpecialConst::NullParticleId;
  verify(h.KickNullParticles() == 2);
  verify(h.Particles.size() == 2);

  Subhalo_t s;
  s.Particles.resize(4);
  s.Nbound = 2;
  s.Particles[0].Id = SpecialConst::NullParticleId;
  s.Particles[0].Type = TypeDM;
  s.Particles[1].Id = 2;
  s.Particles[1].Type = TypeDM;
  s.Particles[2].Id = 3;
  s.Particles[2].Type = TypeDM;
  s.Particles[3].Id = SpecialConst::NullParticleId;
  s.Particles[3].Type = TypeDM;
  verify(s.KickNullParticles() == 2);
  verify(s.Nbound == 1);
  verify(s.Particles.size() == 2);
#endif
}

int main()
{
  test_linkedlist();
  test_swap_and_glob();
  test_invalid_pid_exception();
  test_comp_id_and_order();
  test_index_tables();
  test_kick_null_particles();
  return 0;
}

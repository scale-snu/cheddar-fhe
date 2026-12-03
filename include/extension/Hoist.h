#pragma once

#include <complex>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>

#include "core/Context.h"
#include "core/EvkMap.h"
#include "core/EvkRequest.h"

namespace cheddar {

using Message = std::vector<std::complex<double>>;
using PlainHoistMap = std::map<int, std::map<int, Message>>;

/**
 * @brief This class implements the baby-step/giant-step (BSGS) technique
 * used to efficiently evaluate multiple ciphertext rotations combined with
 * plaintext multiplications. The main use case is linear transformation.
 * This implementation supports the "Double Hoisting" technique from
 * Jean-Philippe Bossuat, Christian Mouchet, Juan Troncoso-Pastoriza, and
 * Jean-Pierre Hubaux. "Efficient Bootstrapping for Approximate Homomorphic
 * Encryption with Non-sparse Keys". Advances in Cryptology – EUROCRYPT 2021.
 *
 * @tparam word uint32_t or uint64_t
 */
template <typename word>
class HoistHandler {
 private:
  using Dv = DeviceVector<word>;
  using Ct = Ciphertext<word>;
  using Pt = Plaintext<word>;
  using Evk = EvaluationKey<word>;
  using Complex = std::complex<double>;

  int pt_level_;
  double pt_scale_;

  std::set<int> bs_indices_;
  std::vector<int> gs_indices_;

  static inline bool cm_populated_ = false;

  static constexpr int max_fused_bs_ = 128;

  struct HoistPt {
    Dv mx;
    int num_slots;
  };

  NPInfo pt_np_;
  int plaintext_log_stride_ = 0;
  std::map<int, std::map<int, HoistPt>> hoist_pt_map_;

  // initialization-related methods
  void ExtractRotationIndices(const PlainHoistMap &hoist_map);
  void CompilePlaintexts(ConstContextPtr<word> context,
                         const PlainHoistMap &hoist_map);
  void CompressPlaintexts(int log_degree);
  std::pair<int, int> CheckStrideMinKS() const;

  // optimization-related methods
  bool CanFuseBSGS(const Parameter<word> &param, const NPInfo &input_np) const;
  void EvaluateFusedBSGS(ConstContextPtr<word> context, Ct &res,
                         const Ct &input, const EvkMap<word> &evk_map) const;

  void GSFusedPAccum(ConstContextPtr<word> context, std::map<int, Ct> &results,
                     const std::vector<int> &gs_indices,
                     const std::map<int, Ct> &bs) const;
  void BSFusedKeyMult(ConstContextPtr<word> context, std::map<int, Ct> &res,
                      const std::vector<Dv> &a_modup, const Ct &a_orig,
                      const EvkMap<word> &keys,
                      const std::vector<int> &rotations,
                      const Dv &input_bx_pseudo_modup) const;

  // evaluation-related methods
  void EvaluateSingleAccum(ConstContextPtr<word> context, Ct &res,
                           const std::map<int, Ct> &bs,
                           const std::map<int, HoistPt> &pt_map,
                           bool inplace = false) const;
  void MultPlaintext(ConstContextPtr<word> context, Ct &res, const Ct &input,
                     const HoistPt &pt) const;
  void EvaluateFinalModDown(ConstContextPtr<word> context, Ct &res,
                            Ct &final_accum, int input_num_slots,
                            double input_scale) const;
  void EvaluateMinKSBabyStep(ConstContextPtr<word> context,
                             std::map<int, Ct> &bs, const Ct &input,
                             const EvkMap<word> &evk_map) const;
  void EvaluateMinKSGiantStep(ConstContextPtr<word> context, Ct &res,
                              const std::map<int, Ct> &bs,
                              const EvkMap<word> &evk_map) const;

  void EvaluateGiantStepOptimized(ConstContextPtr<word> context, Ct &res,
                                  const std::map<int, Ct> &bs,
                                  const EvkMap<word> &evk_map) const;

 public:
  HoistHandler(ConstContextPtr<word> context, const PlainHoistMap &hoist_map,
               int pt_level, double pt_scale, bool suppress_bs_swap = false,
               bool compress_plaintexts = false);

  HoistHandler(const HoistHandler &) = delete;
  HoistHandler &operator=(const HoistHandler &) = delete;
  HoistHandler(HoistHandler &&) = default;

  void AddRequiredRotations(EvkRequest &req, bool min_ks = false) const;

  void Evaluate(ConstContextPtr<word> context, Ct &res, const Ct &input,
                const EvkMap<word> &evk_map, bool min_ks = false) const;
  void EvaluateBabyStep(ConstContextPtr<word> context, std::map<int, Ct> &bs,
                        const Ct &input, const EvkMap<word> &evk_map,
                        bool min_ks = false) const;
  void EvaluateGiantStep(ConstContextPtr<word> context, Ct &res,
                         const std::map<int, Ct> &bs,
                         const EvkMap<word> &evk_map,
                         bool min_ks = false) const;
};

}  // namespace cheddar

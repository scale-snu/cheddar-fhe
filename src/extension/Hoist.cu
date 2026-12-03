#include "HoistKernels.cuh"
#include "common/Basic.cuh"
#include "common/CommonUtils.h"
#include "common/ConstantMemory.cuh"
#include "core/Execution.h"
#include "extension/Hoist.h"

namespace cheddar {

template <typename word>
void HoistHandler<word>::ExtractRotationIndices(const PlainHoistMap &hoist_map) {
  bs_indices_.clear();
  gs_indices_.clear();
  for (const auto &[gs_idx, bs_map] : hoist_map) {
    gs_indices_.push_back(gs_idx);
    for (const auto &[bs_idx, _] : bs_map) {
      bs_indices_.insert(bs_idx);
    }
  }
}

template <typename word>
void HoistHandler<word>::CompilePlaintexts(ConstContextPtr<word> context,
                                           const PlainHoistMap &hoist_map) {
  for (const auto &[gs_idx, bs_map] : hoist_map) {
    hoist_pt_map_.try_emplace(gs_idx, std::map<int, HoistPt>{});
    for (const auto &[bs_idx, message] : bs_map) {
      Pt encoded;
      context->encoder_.Encode(encoded, pt_level_, pt_scale_, message,
                               context->param_.alpha_);
      hoist_pt_map_.at(gs_idx).try_emplace(
          bs_idx,
          HoistPt{std::move(encoded.mx_), encoded.GetNumSlots()});
    }
  }
}

template <typename word>
HoistHandler<word>::HoistHandler(ConstContextPtr<word> context,
                                 const PlainHoistMap &hoist_map, int pt_level,
                                 double pt_scale, bool suppress_bs_swap,
                                 bool compress_plaintexts)
    : pt_level_(pt_level),
      pt_scale_(pt_scale),
      pt_np_(context->param_.LevelToNP(pt_level, context->param_.alpha_)) {
  AssertTrue(hoist_map.size() > 0, "Hoist: hoist_map should not be empty");
  ExtractRotationIndices(hoist_map);
  // Keep larger BS sets in BS order for the split evaluator.
  if (kOptimizeAutomorphism && !suppress_bs_swap && gs_indices_.size() == 1 &&
      gs_indices_.front() == 0 && bs_indices_.size() <= kernel::kBSGSMaxBS &&
      !CanFuseBSGS(context->param_, context->param_.LevelToNP(pt_level_))) {
    PlainHoistMap optimized;

    for (const auto &[bs_idx, msg] : hoist_map.begin()->second) {
      int msg_size = msg.size();
      optimized.try_emplace(bs_idx, std::map<int, Message>{});

      optimized[bs_idx].try_emplace(0, msg_size);
      for (int i = 0; i < msg_size; i++) {
        optimized[bs_idx][0][(i + bs_idx) % msg_size] = msg.at(i);
      }
    }
    ExtractRotationIndices(optimized);
    CompilePlaintexts(context, optimized);
  } else {
    CompilePlaintexts(context, hoist_map);
  }
  if (compress_plaintexts) CompressPlaintexts(context->param_.log_degree_);
  if (!cm_populated_) {
    PopulateConstantMemory(context->param_);
    cm_populated_ = true;
  }
}

template <typename word>
void HoistHandler<word>::CompressPlaintexts(int log_degree) {
  const uint32_t initial_log = log_degree;
  DeviceVector<uint32_t> common(1);
  const auto stream = gpu::stream();
  AssertTrue(cudaMemcpyAsync(common.data(), &initial_log, sizeof(initial_log),
                             cudaMemcpyHostToDevice, stream) == cudaSuccess,
             "Hoist: failed to initialize compression validation");
  for (const auto &[g, plaintexts] : hoist_pt_map_) {
    for (const auto &[b, pt] : plaintexts) {
      const int size = pt.mx.size();
      kernel::FindPlaintextCompressionLog<word>
          <<<DivCeil(size, 256), 256, 0, stream>>>(
              pt.mx.data(), size, log_degree, common.data());
    }
  }
  uint32_t actual = 0;
  AssertTrue(cudaMemcpyAsync(&actual, common.data(), sizeof(actual),
                             cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                 cudaStreamSynchronize(stream) == cudaSuccess,
             "Hoist: plaintext compression validation failed");
  if (actual == 0) return;
  for (auto &[g, plaintexts] : hoist_pt_map_) {
    for (auto &[b, pt] : plaintexts) {
      const int size = pt.mx.size() >> actual;
      Dv compact(size);
      kernel::PackPlaintext<word><<<DivCeil(size, 256), 256, 0, stream>>>(
          compact.data(), pt.mx.data(), size, actual);
      // Replace the allocation; resize alone can retain the original capacity.
      pt.mx = std::move(compact);
    }
  }
  plaintext_log_stride_ = actual;
}

template <typename word>
std::pair<int, int> HoistHandler<word>::CheckStrideMinKS() const {
  int non_zero_bs = 0;
  int bs_gcd = 0;
  int max_bs = 0;
  for (const auto &bs_idx : bs_indices_) {
    if (bs_idx == 0) continue;
    bs_gcd = GCD(bs_gcd, bs_idx);  // it's okay to put 0 in GCD
    non_zero_bs += 1;
    max_bs = Max(max_bs, bs_idx);
  }
  AssertTrue(non_zero_bs * bs_gcd == max_bs,
             "MinKS does not apply to the given hoist map baby-step sequence");

  int non_zero_gs = 0;
  int gs_gcd = 0;
  int max_gs = 0;
  for (const auto &gs_idx : gs_indices_) {
    if (gs_idx == 0) continue;
    gs_gcd = GCD(gs_gcd, gs_idx);  // it's okay to put 0 in GCD
    non_zero_gs += 1;
    max_gs = Max(max_gs, gs_idx);
  }
  AssertTrue(non_zero_gs * gs_gcd == max_gs,
             "MinKS does not apply to the given hoist map giant-step sequence");
  return {bs_gcd, gs_gcd};
}

template <typename word>
bool HoistHandler<word>::CanFuseBSGS(const Parameter<word> &param,
                                     const NPInfo &input_np) const {
  if (!kFuseBSGS || !kFuseBSKeyMult || !kFuseGSPAccum || !kOptimizeAutomorphism)
    return false;
  const int num_bs = bs_indices_.size();
  const int num_gs = gs_indices_.size();
  if ((num_bs == 1 && *bs_indices_.begin() == 0) ||
      (num_gs == 1 && gs_indices_.front() == 0 &&
       num_bs <= kernel::kFusedMaxBS) ||
      num_gs > kernel::kFusedMaxGS || num_bs > kernel::kBSGSMaxBS ||
      num_bs * num_gs > kernel::kBSGSMaxPlaintexts)
    return false;

  const int prime_offset = param.GetMaxNumTer() - input_np.num_ter_;
  const int beta = DivCeil(input_np.GetNumQ() + prime_offset, param.alpha_);
  const int num_digits = beta - prime_offset / param.alpha_;
  return num_digits > 0 && num_digits <= kernel::kFusedMaxKM;
}

template <typename word>
void HoistHandler<word>::BSFusedKeyMult(
    ConstContextPtr<word> context, std::map<int, Ct> &results,
    const std::vector<Dv> &modup, const Ct &input, const EvkMap<word> &keys,
    const std::vector<int> &rotations, const Dv &pseudo_b) const {
  AssertFalse(rotations.empty(), "Hoist: empty baby-step rotations");
  const auto &param = context->param_;
  const NPInfo input_np = input.GetNP();
  const int num_aux = keys.GetRotationKey(rotations.front()).GetNP().num_aux_;
  const NPInfo np(input_np.num_main_, input_np.num_ter_, num_aux);
  const int prime_offset = param.GetMaxNumTer() - input_np.num_ter_;
  const int beta = DivCeil(input_np.GetNumQ() + prime_offset, num_aux);
  const int first_digit = prime_offset / num_aux;
  const int num_digits = beta - first_digit;
  AssertTrue(num_digits > 0 && num_digits <= kernel::kSplitMaxKM &&
                 static_cast<int>(modup.size()) >= beta,
             "Hoist: incompatible baby-step decomposition");
  const auto *primes = param.GetPrimesPtr(np);
  const auto *inv_primes = param.GetInvPrimesPtr(np);

  for (size_t start = 0; start < rotations.size();
       start += kernel::kFusedMaxBS) {
    const int count = Min<int>(kernel::kFusedMaxBS, rotations.size() - start);
    kernel::BSPointers<word> ptrs;
    for (int k = 0; k < num_digits; ++k) {
      ptrs.modup[k] = modup[first_digit + k].data();
    }
    for (int r = 0; r < count; ++r) {
      const int rotation = rotations[start + r];
      AssertTrue(rotation > 0 && rotation < param.degree_ / 2,
                 "Hoist: invalid baby-step rotation");
      const auto &key = keys.GetRotationKey(rotation);
      AssertTrue(key.GetBeta() >= beta && key.GetNP().num_aux_ == num_aux &&
                     key.GetNP().GetNumQ() >= input_np.GetNumQ() + prime_offset,
                 "Hoist: incompatible rotation key");
      for (int k = 0; k < num_digits; ++k) {
        ptrs.key_b[r][k] =
            key.bx_[first_digit + k].data() + prime_offset * param.degree_;
        ptrs.key_a[r][k] =
            key.ax_[first_digit + k].data() + prime_offset * param.degree_;
      }
      ptrs.key_extra[r] = key.AxConstView(0, prime_offset).QSize() -
                          input_np.GetNumQ() * param.degree_;
      // The split kernel scatters using the inverse automorphism.
      ptrs.galois[r] = param.GetGaloisFactor(param.degree_ / 2 - rotation);
      auto &ct = results.at(rotation);
      AssertTrue(&ct != &input, "Hoist: baby-step result aliases input");
      ct.RemoveRx();
      ct.ModifyNP(np);
      ct.SetScale(input.GetScale());
      ct.SetNumSlots(input.GetNumSlots());
      ptrs.dst_b[r] = ct.bx_.data();
      ptrs.dst_a[r] = ct.ax_.data();
    }
    kernel::LaunchBSFused(ptrs, num_digits, count, primes, inv_primes,
                          input_np.GetNumQ(), pseudo_b.data(),
                          np.GetNumTotal() * param.degree_);
  }
}

template <typename word>
void HoistHandler<word>::GSFusedPAccum(ConstContextPtr<word> context,
                                       std::map<int, Ct> &results,
                                       const std::vector<int> &giant_steps,
                                       const std::map<int, Ct> &baby) const {
  const auto &first_ct = baby.begin()->second;
  const NPInfo np = first_ct.GetNP();
  const double scale = first_ct.GetScale() * pt_scale_;
  int num_slots = first_ct.GetNumSlots();
  for (int g : giant_steps) {
    for (const auto &[b, pt] : hoist_pt_map_.at(g)) {
      const auto &ct = baby.at(b);
      AssertTrue(ct.GetNP() == np, "Hoist: baby-step primes mismatch");
      context->AssertSameScale(scale, ct.GetScale() * pt_scale_);
      num_slots = Max(num_slots, ct.GetNumSlots(), pt.num_slots);
    }
  }
  for (auto &[g, ct] : results) {
    ct.RemoveRx();
    ct.ModifyNP(np);
    ct.SetScale(scale);
    ct.SetNumSlots(num_slots);
  }
  const std::vector<int> baby_steps(bs_indices_.begin(), bs_indices_.end());
  const auto *primes = context->param_.GetPrimesPtr(np);
  const auto *inv_primes = context->param_.GetInvPrimesPtr(np);
  for (size_t gs = 0; gs < giant_steps.size(); gs += kernel::kFusedMaxGS) {
    const int num_gs = Min<int>(kernel::kFusedMaxGS, giant_steps.size() - gs);
    for (size_t bs = 0; bs < baby_steps.size(); bs += kernel::kFusedMaxBS) {
      const int num_bs = Min<int>(kernel::kFusedMaxBS, baby_steps.size() - bs);
      kernel::GSPointers<word> ptrs;
      ptrs.log_stride = plaintext_log_stride_;
      for (int g = 0; g < num_gs; ++g) {
        const int giant = giant_steps[gs + g];
        const auto &pts = hoist_pt_map_.at(giant);
        ptrs.dst_b[g] = results.at(giant).bx_.data();
        ptrs.dst_a[g] = results.at(giant).ax_.data();
        for (int b = 0; b < num_bs; ++b) {
          const int baby_step = baby_steps[bs + b];
          auto it = pts.find(baby_step);
          if (it == pts.end()) continue;
          ptrs.plaintext[g][b] = it->second.mx.data();
          ptrs.baby_b[b] = baby.at(baby_step).bx_.data();
          ptrs.baby_a[b] = baby.at(baby_step).ax_.data();
        }
      }
      kernel::LaunchGSFused(ptrs, num_bs, num_gs, bs != 0, primes, inv_primes,
                            np.GetNumTotal() * context->param_.degree_);
    }
  }
}

template <typename word>
void HoistHandler<word>::EvaluateSingleAccum(
    ConstContextPtr<word> context, Ct &res, const std::map<int, Ct> &bs,
    const std::map<int, HoistPt> &pt_map, bool inplace) const {
  const auto &first_ct = bs.at(pt_map.begin()->first);
  const NPInfo np = first_ct.GetNP();
  const double scale = first_ct.GetScale() * pt_scale_;
  int num_slots = first_ct.GetNumSlots();
  AssertTrue(pt_np_.num_main_ == np.num_main_ &&
                 pt_np_.num_ter_ == np.num_ter_ &&
                 pt_np_.num_aux_ >= np.num_aux_,
             "Hoist: plaintext primes mismatch");
  for (const auto &[b, pt] : pt_map) {
    const auto &ct = bs.at(b);
    AssertTrue(ct.GetNP() == np, "Hoist: baby-step primes mismatch");
    context->AssertSameScale(scale, ct.GetScale() * pt_scale_);
    num_slots = Max(num_slots, ct.GetNumSlots(), pt.num_slots);
  }
  res.RemoveRx();
  res.ModifyNP(np);
  res.SetScale(scale);
  res.SetNumSlots(num_slots);
  const auto *primes = context->param_.GetPrimesPtr(np);
  const auto *inv_primes = context->param_.GetInvPrimesPtr(np);
  auto it = pt_map.begin();
  bool accumulate = inplace;
  while (it != pt_map.end()) {
    kernel::GSPointers<word> ptrs;
    ptrs.log_stride = plaintext_log_stride_;
    ptrs.dst_b[0] = res.bx_.data();
    ptrs.dst_a[0] = res.ax_.data();
    int count = 0;
    for (; count < kernel::kFusedMaxBS && it != pt_map.end(); ++count, ++it) {
      const auto &ct = bs.at(it->first);
      ptrs.baby_b[count] = ct.bx_.data();
      ptrs.baby_a[count] = ct.ax_.data();
      ptrs.plaintext[0][count] = it->second.mx.data();
    }
    kernel::LaunchGSFused(ptrs, count, 1, accumulate, primes, inv_primes,
                          np.GetNumTotal() * context->param_.degree_);
    accumulate = true;
  }
}

template <typename word>
void HoistHandler<word>::MultPlaintext(ConstContextPtr<word> context, Ct &res,
                                       const Ct &input,
                                       const HoistPt &pt) const {
  const NPInfo np = input.GetNP();
  AssertTrue(np == pt_np_, "Hoist: plaintext primes mismatch");
  AssertFalse(input.HasRx(), "Hoist: input should be relinearized");
  const double scale = input.GetScale() * pt_scale_;
  const int slots = Max(input.GetNumSlots(), pt.num_slots);
  if (&res != &input) {
    res.RemoveRx();
    res.ModifyNP(np);
  }
  res.SetScale(scale);
  res.SetNumSlots(slots);
  kernel::GSPointers<word> ptrs;
  ptrs.log_stride = plaintext_log_stride_;
  ptrs.baby_b[0] = input.bx_.data();
  ptrs.baby_a[0] = input.ax_.data();
  ptrs.plaintext[0][0] = pt.mx.data();
  ptrs.dst_b[0] = res.bx_.data();
  ptrs.dst_a[0] = res.ax_.data();
  kernel::LaunchGSFused(ptrs, 1, 1, false, context->param_.GetPrimesPtr(np),
                        context->param_.GetInvPrimesPtr(np),
                        np.GetNumTotal() * context->param_.degree_);
}

template <typename word>
void HoistHandler<word>::EvaluateFinalModDown(ConstContextPtr<word> context,
                                              Ct &res, Ct &final_accum,
                                              int input_num_slots,
                                              double input_scale) const {
  NPInfo next_np = context->param_.LevelToNP(pt_level_ - 1);
  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);

  NPInfo np(next_np.num_main_, next_np.num_ter_, 0);

  // this may not be handled properly by intermediate operations
  res.ModifyNP(np);

  int num_slots = input_num_slots;
  for (auto &[_, pt_map] : hoist_pt_map_) {
    for (auto &[_, pt] : pt_map) {
      num_slots = Max(num_slots, pt.num_slots);
    }
  }
  res.SetNumSlots(num_slots);

  DvView<word> res_bx = res.BxView();
  DvView<word> res_ax = res.AxView();
  gpu::parallel(
      [&] {
        mod_switcher.ModDownAndRescale(res_bx, final_accum.BxConstView());
      },
      [&] {
        mod_switcher.ModDownAndRescale(res_ax, final_accum.AxConstView());
      });

  res.SetScale(pt_scale_ * input_scale /
               context->param_.GetRescalePrimeProd(pt_level_));
}

template <typename word>
void HoistHandler<word>::EvaluateMinKSBabyStep(
    ConstContextPtr<word> context, std::map<int, Ct> &bs, const Ct &input,
    const EvkMap<word> &evk_map) const {
  auto [bs_stride, _] = CheckStrideMinKS();
  AssertTrue(bs.empty(), "Hoist: bs should be empty");
  for (const auto &bs_idx : bs_indices_) {
    bs.try_emplace(bs_idx, NPInfo(0, 0, 0));
    if (bs_idx == 0) {
      context->Copy(bs[0], input);
    } else {
      int prev_bs_idx = bs_idx - bs_stride;
      AssertTrue(bs.find(prev_bs_idx) != bs.end(),
                 "Hoist: MinKS baby-step sequence is not complete");
      context->HRot(bs[bs_idx], bs[prev_bs_idx],
                    evk_map.GetRotationKey(bs_stride), bs_stride);
    }
  }
}

template <typename word>
void HoistHandler<word>::EvaluateMinKSGiantStep(
    ConstContextPtr<word> context, Ct &res, const std::map<int, Ct> &bs,
    const EvkMap<word> &evk_map) const {
  // Reversed traversal
  AssertFalse(bs.empty(), "Hoist: bs should not be empty");

  auto [_, gs_stride] = CheckStrideMinKS();
  Ct accum;
  int prev_gs_idx = 0;
  bool first = true;
  for (auto it = hoist_pt_map_.rbegin(); it != hoist_pt_map_.rend(); it++) {
    int gs_idx = it->first;
    const auto &pt_map = it->second;
    EvaluateSingleAccum(context, accum, bs, pt_map, !first);
    if (!first) {
      AssertTrue(prev_gs_idx == gs_idx + gs_stride,
                 "Hoist: MinKS giant-step sequence is not complete");
    }
    if (gs_idx != 0) {
      context->HRot(accum, accum, evk_map.GetRotationKey(gs_stride), gs_stride);
    } else {
      AssertTrue(first || prev_gs_idx == gs_stride,
                 "Hoist: MinKS giant-step sequence is not complete");
    }
    first = false;
    prev_gs_idx = gs_idx;
  }
  context->Rescale(res, accum);
}

template <typename word>
void HoistHandler<word>::Evaluate(ConstContextPtr<word> context, Ct &res,
                                  const Ct &input, const EvkMap<word> &evk_map,
                                  bool min_ks) const {
  if (!min_ks && CanFuseBSGS(context->param_, input.GetNP())) {
    EvaluateFusedBSGS(context, res, input, evk_map);
    return;
  }
  std::map<int, Ct> bs;
  EvaluateBabyStep(context, bs, input, evk_map, min_ks);
  EvaluateGiantStep(context, res, bs, evk_map, min_ks);
}

template <typename word>
void HoistHandler<word>::EvaluateBabyStep(ConstContextPtr<word> context,
                                          std::map<int, Ct> &bs,
                                          const Ct &input,
                                          const EvkMap<word> &evk_map,
                                          bool min_ks) const {
  NPInfo input_np = input.GetNP();
  int num_main_primes = input_np.num_main_;
  int num_ter_primes = input_np.num_ter_;
  int num_q_primes = input_np.GetNumQ();
  int num_p_primes = context->param_.alpha_;
  int prime_offset = context->param_.GetMaxNumTer() - input_np.num_ter_;
  int beta = DivCeil(num_q_primes + prime_offset, num_p_primes);
  int degree = context->param_.degree_;
  AssertTrue(num_q_primes == context->param_.LevelToNP(pt_level_).GetNumQ(),
             "Hoist: input level mismatch");
  AssertTrue(input.GetNP().num_aux_ == 0, "Hoist: input should be mod-down");
  AssertFalse(input.HasRx(), "Hoist: input should be relinearized");

  if (bs_indices_.size() == 1 && *bs_indices_.begin() == 0) {
    bs.try_emplace(0, NPInfo(num_main_primes, num_ter_primes, 0));
    context->Copy(bs[0], input);
    return;
  }

  if (min_ks) {
    EvaluateMinKSBabyStep(context, bs, input, evk_map);
    return;
  }

  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);

  // hoisted evaluation
  AssertTrue(bs.empty(), "Hoist: bs should be empty");

  // 1. ModUp
  std::vector<Dv> tmp_modup;
  std::vector<DvView<word>> tmp_modup_view;
  for (int i = 0; i < beta; i++) {
    tmp_modup.emplace_back((num_q_primes + num_p_primes) * degree);
    tmp_modup_view.push_back(tmp_modup[i].View(num_p_primes * degree));
  }
  mod_switcher.ModUp(tmp_modup_view, input.AxConstView());

  // 2. Baby-step rotations
  Dv *input_bx_pseudo_modup;

  DvConstView<word> p_prod_view(context->p_prod_.data() + prime_offset,
                                num_q_primes);
  Dv pseudo_modup_tmp;

  NPInfo modup_np(num_main_primes, num_ter_primes, num_p_primes);

  // Special handling for bs_idx = 0 case
  if (bs_indices_.find(0) == bs_indices_.end()) {
    pseudo_modup_tmp.resize(num_q_primes * degree);
    DvView<word> pseudo_modup_tmp_view = pseudo_modup_tmp.View();
    mod_switcher.PseudoModUp(pseudo_modup_tmp_view, input.BxConstView(),
                             p_prod_view);
    pseudo_modup_tmp.ZeroExtend(num_p_primes * degree);
    input_bx_pseudo_modup = &pseudo_modup_tmp;
  } else {
    bs.try_emplace(0, input_np);
    bs[0].SetScale(input.GetScale());
    bs[0].SetNumSlots(input.GetNumSlots());
    DvView<word> bs_0_bx_view = bs[0].BxView();
    DvView<word> bs_0_ax_view = bs[0].AxView();
    mod_switcher.PseudoModUp(bs_0_bx_view, input.BxConstView(), p_prod_view);
    mod_switcher.PseudoModUp(bs_0_ax_view, input.AxConstView(), p_prod_view);
    bs[0].bx_.ZeroExtend(num_p_primes * degree);
    bs[0].ax_.ZeroExtend(num_p_primes * degree);
    bs[0].ModifyNP(modup_np);
    input_bx_pseudo_modup = &(bs[0].bx_);
  }

  // We can fuse KeyMult, MAC, and Automorphism together for better performance,
  // it reduces the number of global memory reads/writes for the intermediate
  // results and ModUp(a).
  bool can_fuse_bs = beta <= kernel::kSplitMaxKM;
  if (kFuseBSKeyMult && can_fuse_bs) {
    std::vector<int> rotations;
    for (const auto &bs_idx : bs_indices_) {
      if (bs_idx != 0) {
        bs.try_emplace(bs_idx, modup_np);
        rotations.push_back(bs_idx);
      }
    }
    BSFusedKeyMult(context, bs, tmp_modup, input, evk_map, rotations,
                   *input_bx_pseudo_modup);
  } else {
    Ct tmp(modup_np);

    for (const auto &bs_idx : bs_indices_) {
      if (bs_idx != 0) {
        const auto &key = evk_map.GetRotationKey(bs_idx);
        bs.try_emplace(bs_idx, modup_np);

        // KeyMult
        context->MultKeyNoModDown(tmp, tmp_modup, input, key);
        DvView<word> tmp_bx_q_view(tmp.bx_.data(), num_q_primes * degree, 0);
        std::vector<DvView<word>> tmp_bx_view = {tmp_bx_q_view};
        std::vector<DvConstView<word>> tmp_bx_const_view = {tmp_bx_q_view};
        std::vector<DvConstView<word>> input_bx_pseudo_modup_view = {
            DvConstView<word>((*input_bx_pseudo_modup).data(),
                              num_q_primes * degree, 0)};
        // MAC
        context->elem_handler_.Add(tmp_bx_view, input_np, tmp_bx_const_view,
                                   {(*input_bx_pseudo_modup).ConstView()});
        // Automorphism
        context->Permute(bs[bs_idx], tmp, bs_idx);
      }
    }
  }
}

// 3. Giant-step accumulation and rotations

template <typename word>
void HoistHandler<word>::EvaluateGiantStep(ConstContextPtr<word> context,
                                           Ct &res, const std::map<int, Ct> &bs,
                                           const EvkMap<word> &evk_map,
                                           bool min_ks) const {
  AssertFalse(bs.empty(), "Hoist: bs should not be empty");
  const Ct &ref_ct = bs.begin()->second;
  NPInfo ref_np = ref_ct.GetNP();
  int num_aux_primes = context->param_.alpha_;
  NPInfo q_prime_np(ref_np.num_main_, ref_np.num_ter_, 0);
  NPInfo q_p_prime_np(ref_np.num_main_, ref_np.num_ter_, num_aux_primes);
  int prime_offset = context->param_.GetMaxNumTer() - ref_np.num_ter_;
  int num_q_primes = ref_np.GetNumQ();
  int padded_num_q_primes = num_q_primes + prime_offset;
  int beta = DivCeil(padded_num_q_primes, num_aux_primes);
  int input_num_slots = ref_ct.GetNumSlots();
  double input_scale = ref_ct.GetScale();
  int degree = context->param_.degree_;
  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);

  // when only gs indices exits
  if (bs_indices_.size() == 1 && *bs_indices_.begin() == 0) {
    AssertFalse(min_ks, "Hoist: min_ks should be false for bs == 1 case");
    const Ct &ct = bs.begin()->second;
    std::vector<Dv> ax_modup;
    std::vector<DvView<word>> ax_modup_view;
    for (int i = 0; i < beta; i++) {
      ax_modup.emplace_back((num_q_primes + num_aux_primes) * degree);
      ax_modup_view.push_back(ax_modup[i].View(num_aux_primes * degree));
    }
    mod_switcher.ModUp(ax_modup_view, ct.AxConstView());
    std::map<int, Ct> pt_mult;

    Dv *bx_pseudo = nullptr;
    Dv bx_pseudo_tmp;
    DvConstView<word> p_prod_view(context->p_prod_.data() + prime_offset,
                                  num_q_primes);
    if (hoist_pt_map_.find(0) == hoist_pt_map_.end()) {
      bx_pseudo_tmp.resize(num_q_primes * degree);
      DvConstView<word> ct_bx_view(ct.bx_.data(), num_q_primes * degree, 0);
      DvView<word> bx_pseudo_tmp_view = bx_pseudo_tmp.View();
      mod_switcher.PseudoModUp(bx_pseudo_tmp_view, ct_bx_view, p_prod_view);
      bx_pseudo = &bx_pseudo_tmp;
    }

    std::vector<std::vector<DvConstView<word>>> ct_bx_ax_view;
    std::vector<int> rot_indices;

    Ct final_accum;
    bool inplace = false;
    for (const auto &[gs_idx, pt_map] : hoist_pt_map_) {
      const auto &pt = pt_map.begin()->second;

      if (gs_idx == 0) {
        AssertFalse(inplace, "Hoist: inplace should be false for gs_idx == 0");
        pt_mult.try_emplace(0, q_prime_np);
        DvConstView<word> ct_bx_view(ct.bx_.data(), num_q_primes * degree, 0);
        DvConstView<word> ct_ax_view(ct.ax_.data(), num_q_primes * degree, 0);
        DvView<word> final_accum_bx_view = pt_mult.at(0).BxView();
        DvView<word> final_accum_ax_view = pt_mult.at(0).AxView();
        mod_switcher.PseudoModUp(final_accum_bx_view, ct_bx_view, p_prod_view);
        mod_switcher.PseudoModUp(final_accum_ax_view, ct_ax_view, p_prod_view);
        pt_mult.at(0).bx_.ZeroExtend(num_aux_primes * degree);
        pt_mult.at(0).ax_.ZeroExtend(num_aux_primes * degree);
        pt_mult.at(0).ModifyNP(q_p_prime_np);
        bx_pseudo = &pt_mult.at(0).bx_;
        MultPlaintext(context, final_accum, pt_mult.at(0), pt);

        inplace = true;
        continue;
      }

      const auto &key = evk_map.GetRotationKey(gs_idx);

      pt_mult.try_emplace(gs_idx, q_p_prime_np);

      context->MultKeyNoModDown(pt_mult.at(gs_idx), ax_modup, ct, key);
      DvView<word> pt_mult_bx_view(pt_mult.at(gs_idx).bx_.data(),
                                   num_q_primes * degree, 0);
      std::vector<DvView<word>> pt_mult_bx_view_vec = {pt_mult_bx_view};
      std::vector<DvConstView<word>> bx_pseudo_view = {
          DvView<word>((*bx_pseudo).data(), num_q_primes * degree, 0)};
      context->elem_handler_.Add(pt_mult_bx_view_vec, q_prime_np,
                                 {pt_mult_bx_view}, bx_pseudo_view);
      MultPlaintext(context, pt_mult.at(gs_idx), pt_mult.at(gs_idx), pt);

      ct_bx_ax_view.push_back(
          {pt_mult.at(gs_idx).BxConstView(), pt_mult.at(gs_idx).AxConstView()});
      rot_indices.push_back(gs_idx);
    }

    if (!inplace) {
      final_accum.ModifyNP(q_p_prime_np);
      final_accum.SetScale(input_scale);
      final_accum.SetNumSlots(input_num_slots);
    }
    if (rot_indices.size() != 0) {
      auto final_accum_view = final_accum.ViewVector();
      auto final_accum_const_view = final_accum.ConstViewVector();
      if (inplace) {
        ct_bx_ax_view.push_back(final_accum_const_view);
      }
      context->elem_handler_.PermuteAccum(final_accum_view, q_p_prime_np,
                                          rot_indices, ct_bx_ax_view);
    }
    EvaluateFinalModDown(context, res, final_accum, input_num_slots,
                         input_scale);
    return;
  }

  if (min_ks) {
    EvaluateMinKSGiantStep(context, res, bs, evk_map);
    return;
  }

  if (kOptimizeAutomorphism) {
    EvaluateGiantStepOptimized(context, res, bs, evk_map);
    return;
  }

  Ct tmp, accum;
  // 3-1. simplified sequence for non-BSGS accumulation.
  if (gs_indices_.size() == 1 && gs_indices_.at(0) == 0) {
    EvaluateSingleAccum(context, accum, bs, hoist_pt_map_.begin()->second);
    EvaluateFinalModDown(context, res, accum, input_num_slots, input_scale);
    return;
  }

  // 3-2. regular BSGS accumulation sequence
  Ct final_accum;
  bool final_accum_init = false;
  std::vector<Dv> tmp_modup;
  std::vector<DvView<word>> tmp_modup_view;
  for (int i = 0; i < beta; i++) {
    tmp_modup.emplace_back((num_q_primes + num_aux_primes) * degree);
    tmp_modup_view.push_back(tmp_modup[i].View(num_aux_primes * degree));
  }
  Dv tmp_moddown(num_q_primes * degree);
  for (const auto &[gs_idx, pt_map] : hoist_pt_map_) {
    if (gs_idx == 0 && final_accum_init == false) {
      EvaluateSingleAccum(context, final_accum, bs, pt_map);
      final_accum_init = true;
      continue;
    } else {
      EvaluateSingleAccum(context, accum, bs, pt_map);
    }

    // giant-step rotation
    if (gs_idx != 0) {
      // Perform mod_down and re mod_up --> mult key(gs_idx) --> permute
      DvView<word> tmp_moddown_view = tmp_moddown.View(0);
      mod_switcher.ModDown(tmp_moddown_view, accum.AxConstView());
      mod_switcher.ModUp(tmp_modup_view, tmp_moddown.ConstView());
      const auto &key = evk_map.GetRotationKey(gs_idx);
      context->MultKeyNoModDown(tmp, tmp_modup, accum, key);
      std::vector<DvView<word>> tmp_bx_view = {tmp.BxView()};

      context->elem_handler_.Add(tmp_bx_view, q_p_prime_np, {tmp.BxConstView()},
                                 {accum.BxConstView()});
      if (!final_accum_init) {
        context->Permute(final_accum, tmp, gs_idx);
        final_accum_init = true;
        continue;
      } else {
        context->Permute(accum, tmp, gs_idx);
      }
    }

    // we cannot use context->Add which checks for the use of the same
    // primes
    context->Add(final_accum, final_accum, accum);
  }
  EvaluateFinalModDown(context, res, final_accum, input_num_slots, input_scale);
}

template <typename word>
void HoistHandler<word>::EvaluateGiantStepOptimized(
    ConstContextPtr<word> context, Ct &res, const std::map<int, Ct> &bs,
    const EvkMap<word> &evk_map) const {
  AssertFalse(bs.empty(), "Hoist: bs should not be empty");
  const Ct &ref_ct = bs.begin()->second;

  NPInfo ref_ct_np = ref_ct.GetNP();
  int num_q_primes = ref_ct_np.GetNumQ();
  int num_p_primes = ref_ct_np.num_aux_;
  int prime_offset = context->param_.GetMaxNumTer() - ref_ct_np.num_ter_;
  int beta = DivCeil(num_q_primes + prime_offset, num_p_primes);
  int input_num_slots = ref_ct.GetNumSlots();
  double input_scale = ref_ct.GetScale();
  int degree = context->param_.degree_;
  auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);

  Ct tmp;

  // 3-1. simplified sequence for non-BSGS accumulation.
  // But this should not occur in optimized cases
  if (gs_indices_.size() == 1 && gs_indices_.at(0) == 0) {
    EvaluateSingleAccum(context, tmp, bs, hoist_pt_map_.begin()->second);
    EvaluateFinalModDown(context, res, tmp, input_num_slots, input_scale);
    return;
  }

  // 3-2. regular BSGS accumulation sequence
  std::map<int, Ct> accum;
  const bool gs_idx_0_exists = hoist_pt_map_.count(0) != 0;
  Ct *final_accum;
  accum.try_emplace(0, ref_ct_np);
  final_accum = &accum[0];

  for (const auto &[gs_idx, pt_map] : hoist_pt_map_) {
    accum.try_emplace(gs_idx, ref_ct_np);
  }

  // Plaintext multiplication for all baby-step results and accumulation.
  // We can fuse the plaintext multiplication and accumulation.
  bool can_fuse_gs = bs_indices_.size() <= max_fused_bs_;
  if (kFuseGSPAccum && can_fuse_gs) {
    GSFusedPAccum(context, accum, gs_indices_, bs);
  } else {
    for (const auto &[gs_idx, pt_map] : hoist_pt_map_) {
      EvaluateSingleAccum(context, accum.at(gs_idx), bs, pt_map);
    }
  }

  // giant-step rotation and accumulation
  std::vector<Dv> tmp_modup;
  std::vector<DvView<word>> tmp_modup_view;
  for (int i = 0; i < beta; i++) {
    tmp_modup.emplace_back((num_q_primes + num_p_primes) * degree);
    tmp_modup_view.push_back(tmp_modup[i].View(num_p_primes * degree));
  }
  Dv tmp_moddown(num_q_primes * degree);

  bool first = true;
  for (const auto &[gs_idx, ct] : accum) {
    if (gs_idx == 0) continue;

    DvView<word> tmp_moddown_view = tmp_moddown.View(0);
    mod_switcher.ModDown(tmp_moddown_view, ct.AxConstView());
    mod_switcher.ModUp(tmp_modup_view, tmp_moddown_view);
    const auto &key = evk_map.GetRotationKey(gs_idx);

    if (first && !gs_idx_0_exists) {
      context->MultKeyNoModDown(*final_accum, tmp_modup, ct, key);
      context->Permute(*final_accum, *final_accum, gs_idx);
    } else {
      context->MultKeyNoModDown(tmp, tmp_modup, ct, key);
      context->Permute(tmp, tmp, gs_idx);
      context->Add(*final_accum, *final_accum, tmp);
    }
    first = false;
  }

  std::vector<std::vector<DvConstView<word>>> ct_bx_view;
  std::vector<int> rot_indices;
  for (const auto &[gs_idx, ct] : accum) {
    if (gs_idx == 0) continue;
    ct_bx_view.push_back({ct.BxConstView()});
    rot_indices.push_back(gs_idx);
  }
  std::vector<DvView<word>> accum_view_vector = {(*final_accum).BxView()};

  // inplace
  ct_bx_view.push_back({(*final_accum).BxConstView()});
  context->elem_handler_.PermuteAccum(accum_view_vector, ref_ct_np, rot_indices,
                                      ct_bx_view);
  EvaluateFinalModDown(context, res, *final_accum, input_num_slots,
                       input_scale);
}

template <typename word>
void HoistHandler<word>::EvaluateFusedBSGS(ConstContextPtr<word> context,
                                           Ct &res, const Ct &input,
                                           const EvkMap<word> &evk_map) const {
  const int num_bs = bs_indices_.size();
  const int num_gs = gs_indices_.size();
  const auto &param = context->param_;
  const NPInfo input_np = input.GetNP();
  const int num_q = input_np.GetNumQ();
  const int num_p = param.alpha_;
  const int degree = param.degree_;
  const int prime_offset = param.GetMaxNumTer() - input_np.num_ter_;
  const int beta = DivCeil(num_q + prime_offset, num_p);
  // Terminal-prime changes can leave whole decomposition digits unused.
  const int first_digit = prime_offset / num_p;
  const int num_digits = beta - first_digit;
  AssertTrue(input_np == param.LevelToNP(pt_level_),
             "Hoist: input level mismatch");
  AssertFalse(input.HasRx(), "Hoist: input should be relinearized");
  const NPInfo np(input_np.num_main_, input_np.num_ter_, num_p);
  const auto &mod_switcher = context->mod_switch_handlers_.at(pt_level_);
  std::vector<Dv> modup;
  std::vector<DvView<word>> modup_views;
  for (int digit = 0; digit < beta; ++digit) {
    modup.emplace_back((num_q + num_p) * degree);
    modup_views.push_back(modup.back().View(num_p * degree));
  }
  mod_switcher.ModUp(modup_views, input.AxConstView());

  const DvConstView<word> p_prod(context->p_prod_.data() + prime_offset, num_q);
  Dv pseudo_b(num_q * degree);
  auto pseudo_b_view = pseudo_b.View();
  mod_switcher.PseudoModUp(pseudo_b_view, input.BxConstView(), p_prod);
  pseudo_b.ZeroExtend(num_p * degree);
  Dv zero_a;
  if (bs_indices_.count(0)) {
    zero_a.resize(num_q * degree);
    auto zero_a_view = zero_a.View();
    mod_switcher.PseudoModUp(zero_a_view, input.AxConstView(), p_prod);
    zero_a.ZeroExtend(num_p * degree);
  }

  std::map<int, Ct> accum;
  accum.try_emplace(0,
                    np);  // Also reserve a final accumulator if GS=0 is absent.
  int num_slots = input.GetNumSlots();
  const double scale = input.GetScale() * pt_scale_;
  AssertTrue(pt_np_ == np, "Hoist: plaintext primes mismatch");
  for (const auto &[g, plaintexts] : hoist_pt_map_) {
    accum.try_emplace(g, np);
    for (const auto &[b, pt] : plaintexts)
      num_slots = Max(num_slots, pt.num_slots);
  }
  for (auto &[g, ct] : accum) {
    ct.SetScale(scale);
    ct.SetNumSlots(num_slots);
  }

  const word *primes = param.GetPrimesPtr(np);
  const auto *inv_primes = param.GetInvPrimesPtr(np);
  kernel::BSGSPointers<word> ptrs;
  ptrs.log_stride = plaintext_log_stride_;
  for (int k = 0; k < num_digits; ++k) {
    ptrs.modup[k] = modup[first_digit + k].data();
  }
  for (int g = 0; g < num_gs; ++g) {
    ptrs.dst_b[g] = accum.at(gs_indices_[g]).bx_.data();
    ptrs.dst_a[g] = accum.at(gs_indices_[g]).ax_.data();
  }
  int b = 0;
  for (int rotation : bs_indices_) {
    AssertTrue(rotation >= 0 && rotation < degree / 2,
               "Hoist: invalid baby-step rotation");
    ptrs.galois[b] = param.GetGaloisFactor(rotation);
    if (rotation != 0) {
      const auto &key = evk_map.GetRotationKey(rotation);
      AssertTrue(key.GetBeta() >= beta && key.GetNP().num_aux_ == num_p &&
                     key.GetNP().GetNumQ() >= num_q + prime_offset,
                 "Hoist: incompatible rotation key");
      ptrs.key_extra[b] =
          key.AxConstView(0, prime_offset).QSize() - num_q * degree;
      for (int k = 0; k < num_digits; ++k) {
        ptrs.key_b[b * kernel::kFusedMaxKM + k] =
            key.bx_[first_digit + k].data() + prime_offset * degree;
        ptrs.key_a[b * kernel::kFusedMaxKM + k] =
            key.ax_[first_digit + k].data() + prime_offset * degree;
      }
    }
    int g = 0;
    for (const auto &[_, pts] : hoist_pt_map_) {
      const auto it = pts.find(rotation);
      if (it != pts.end()) ptrs.plaintext[b * num_gs + g] = it->second.mx.data();
      ++g;
    }
    ++b;
  }
  kernel::LaunchBSGSFused(ptrs, num_bs, num_gs, num_digits, primes, inv_primes,
                          num_q, pseudo_b.data(), zero_a.data(),
                          np.GetNumTotal() * degree);

  if (num_gs == 1 && gs_indices_.front() == 0) {
    EvaluateFinalModDown(context, res, accum.at(0), input.GetNumSlots(),
                         input.GetScale());
    return;
  }
  const bool gs_idx_0_exists = hoist_pt_map_.count(0) != 0;
  Ct *final_accum = &accum.at(0);
  Ct tmp;
  // giant-step rotation and accumulation
  std::vector<Dv> tmp_modup;
  std::vector<DvView<word>> tmp_modup_view;
  for (int i = 0; i < beta; i++) {
    tmp_modup.emplace_back((num_q + num_p) * degree);
    tmp_modup_view.push_back(tmp_modup[i].View(num_p * degree));
  }
  Dv tmp_moddown(num_q * degree);

  bool first = true;
  for (const auto &[gs_idx, ct] : accum) {
    if (gs_idx == 0) continue;

    DvView<word> tmp_moddown_view = tmp_moddown.View(0);
    mod_switcher.ModDown(tmp_moddown_view, ct.AxConstView());
    mod_switcher.ModUp(tmp_modup_view, tmp_moddown_view);
    const auto &key = evk_map.GetRotationKey(gs_idx);

    if (first && !gs_idx_0_exists) {
      context->MultKeyNoModDown(*final_accum, tmp_modup, ct, key);
      context->Permute(*final_accum, *final_accum, gs_idx);
    } else {
      context->MultKeyNoModDown(tmp, tmp_modup, ct, key);
      context->Permute(tmp, tmp, gs_idx);
      context->Add(*final_accum, *final_accum, tmp);
    }
    first = false;
  }

  std::vector<std::vector<DvConstView<word>>> ct_bx_view;
  std::vector<int> rot_indices;
  for (const auto &[gs_idx, ct] : accum) {
    if (gs_idx == 0) continue;
    ct_bx_view.push_back({ct.BxConstView()});
    rot_indices.push_back(gs_idx);
  }
  std::vector<DvView<word>> accum_view_vector = {(*final_accum).BxView()};

  // inplace
  ct_bx_view.push_back({(*final_accum).BxConstView()});
  context->elem_handler_.PermuteAccum(accum_view_vector, np, rot_indices,
                                      ct_bx_view);
  EvaluateFinalModDown(context, res, *final_accum, input.GetNumSlots(),
                       input.GetScale());
}

template <typename word>
void HoistHandler<word>::AddRequiredRotations(EvkRequest &req,
                                              bool min_ks) const {
  if (min_ks) {
    auto [bs_stride, gs_stride] = CheckStrideMinKS();
    req.AddRequest(bs_stride, pt_level_);
    req.AddRequest(gs_stride, pt_level_);
    return;
  }

  for (const auto &bs_idx : bs_indices_) {
    if (bs_idx == 0) continue;
    req.AddRequest(bs_idx, pt_level_);
  }

  for (const auto &gs_idx : gs_indices_) {
    if (gs_idx == 0) continue;
    req.AddRequest(gs_idx, pt_level_);
  }
}

template class HoistHandler<uint32_t>;
template class HoistHandler<uint64_t>;

}  // namespace cheddar

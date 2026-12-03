#include "extension/BootContext.h"

#include <algorithm>
#include <cmath>

#include "common/Assert.h"
#include "common/CommonUtils.h"
#include "common/PrimeUtils.h"

namespace {

int Log2Scale(double scale) {
  // round log2(scale)
  return static_cast<int>(std::log2(scale) + 0.5);
}

}  // namespace

namespace cheddar {

template <typename word>
ContextPtr<word> BootContext<word>::GetContext() {
  return this->shared_from_this();
}

template <typename word>
ConstContextPtr<word> BootContext<word>::GetContext() const {
  return this->shared_from_this();
}

template <typename word>
std::shared_ptr<BootContext<word>> BootContext<word>::Create(
    const Parameter<word> &param, const BootParameter &boot_param) {
  boot_param.ValidateForContext(param.log_degree_,
                                param.default_encryption_level_);
  return std::shared_ptr<BootContext<word>>(
      new BootContext<word>(param, boot_param));
}

template <typename word>
BootContext<word>::BootContext(const Parameter<word> &param,
                               const BootParameter &boot_param)
    : Base(param), boot_param_{boot_param} {
  // Check if param and boot_param is consistent
  AssertTrue(param.max_level_ == boot_param.max_level_,
             "Parameter mismatch for BootContext");

  const double input_scale = boot_param.stc_first_
                                 ? param.GetScale(boot_param.GetInputLevel())
                                 : param.base_scale_;
  const int log_input_scale = Log2Scale(input_scale);

  std::vector<word> q0 = param.GetPrimeVector(param.LevelToNP(-1));
  double q0_prod = 1.0;
  for (word q : q0) {
    q0_prod *= q;
  }
  const int log_q0_prod = Log2Scale(q0_prod);
  AssertTrue(log_q0_prod <= 62, "Invalid q0_prod");
  AssertTrue(log_input_scale <= 62, "Invalid input scale");

  const int log_message_ratio = boot_param.log_message_ratio_;
  const int log_scaleup = log_q0_prod - log_input_scale - log_message_ratio;
  // The lift expects a message scale near q0 / message_ratio.
  const double scaleup =
      boot_param.stc_first_
          ? std::max(1., std::round(q0_prod /
                                    std::ldexp(input_scale, log_message_ratio)))
          : std::ldexp(1., log_scaleup);
  AssertTrue(scaleup >= 1., "Invalid level zero scaleup");
  const double scaled_input = input_scale * scaleup;

  int log_eval_mod_start_scale =
      Log2Scale(param.GetRescalePrimeProd(boot_param.GetEvalModStartLevel()));
  int actual_K = (1 << boot_param.num_double_angle_) * boot_param.initial_K_;

  double eval_mod_end_scale = (UINT64_C(1) << log_eval_mod_start_scale);
  int eval_mod_levels = boot_param.GetNumEvalModLevels();
  int eval_mod_start_level = boot_param.GetEvalModStartLevel();
  for (int i = 0; i < eval_mod_levels; i++) {
    eval_mod_end_scale = eval_mod_end_scale * eval_mod_end_scale /
                         param.GetRescalePrimeProd(eval_mod_start_level - i);
  }

  // See the development notes for details
  cts_const_ =
      std::ldexp(1.0, log_eval_mod_start_scale - this->param_.log_degree_) /
      (q0_prod * actual_K);
  const double output_scale = param.GetScale(boot_param.GetEndLevel());
  if (boot_param.stc_first_) {
    // StC supplies the fractional part of the normalization before the lift.
    stc_const_ = q0_prod / std::ldexp(scaled_input, log_message_ratio);
    eval_mod_gain_ =
        std::ldexp(output_scale, log_message_ratio) / eval_mod_end_scale;
  } else {
    stc_const_ = (q0_prod * output_scale) / (eval_mod_end_scale * scaled_input);
  }

  this->encoder_.EncodeConstant(scaleup_const_, -1, 1.0, scaleup);

  // Populating mod_max_intt_const_;

  int num_base = q0.size();
  HostVector<word> intt_const(num_base, 1);
  for (int i = 0; i < num_base; i++) {
    word mod_prime = q0[i];
    for (int j = 0; j < num_base; j++) {
      if (i != j)
        intt_const[i] = primeutil::MultMod(intt_const[i], q0[j], mod_prime);
    }
    intt_const[i] = primeutil::MultMod(
        intt_const[i], static_cast<word>(this->param_.degree_), mod_prime);
    intt_const[i] = primeutil::InvMod(intt_const[i], mod_prime);
  }
  CopyHostToDevice(mod_max_intt_const_, intt_const);
}

template <typename word>
double BootContext<word>::GetCtSConst() const {
  return cts_const_;
}

template <typename word>
double BootContext<word>::GetStCConst(BootVariant variant) const {
  return (variant == BootVariant::kImaginaryRemoving ||
          variant == BootVariant::kMergeTwoReal)
             ? stc_const_ / 2
             : stc_const_;
}

template <typename word>
int BootContext<word>::GetBootEnabledNumSlots(int num_slots) const {
  int orig_num_slots = num_slots;
  int half_degree = this->param_.degree_ / 2;
  AssertTrue(num_slots <= half_degree, "num_slots exceeds max_num_slots");
  AssertTrue(IsPowOfTwo(num_slots), "Num slots must be power of 2");
  if (!IsBootPrepared(num_slots)) {
    Warn("BootContext not prepared for num slots: " +
         std::to_string(num_slots));
    num_slots *= 2;
    while (num_slots <= half_degree) {
      if (IsBootPrepared(num_slots)) {
        Warn("Using BootContext prepared for num slots: " +
             std::to_string(num_slots));
        break;
      }
      num_slots *= 2;
    }
    if (num_slots > half_degree) {
      Fail("No BootContext available for num slots: " +
           std::to_string(orig_num_slots));
    }
  }
  return num_slots;
}

template <typename word>
void BootContext<word>::PrepareEvalMod() {
  if (eval_mod_ != nullptr) {
    Warn("EvalMod already prepared");
    return;
  }
  eval_mod_ = std::make_unique<EvalMod<word>>(GetContext(), boot_param_,
                                              eval_mod_gain_);
}

template <typename word>
void BootContext<word>::PrepareEvalSpecialFFT(int num_slots,
                                              BootVariant variant) {
  AssertTrue(IsPowOfTwo(num_slots), "Only power-of-two slots are supported");
  AssertTrue(!boot_param_.stc_first_ || variant == BootVariant::kNormal,
             "StC-first bootstrapping requires the normal variant");
  // TODO: Implement PrepareBootConversionMatrices
  eval_fft_.try_emplace(num_slots, GetContext(), boot_param_, num_slots,
                        GetCtSConst(), GetStCConst(variant));
  boot_variant_.try_emplace(num_slots, variant);
}

template <typename word>
bool BootContext<word>::IsBootPrepared(int num_slots) const {
  return (eval_mod_ != nullptr) &&
         (eval_fft_.find(num_slots) != eval_fft_.end());
}

template <typename word>
void BootContext<word>::AddRequiredRotations(EvkRequest &req, int num_slots,
                                             bool min_ks) const {
  int max_num_slots = this->param_.degree_ / 2;
  num_slots = GetBootEnabledNumSlots(num_slots);
  // Trace and rotations for possible slot modification after StC
  for (int ns = num_slots; ns < max_num_slots; ns *= 2) {
    req.AddRequest(ns, boot_param_.GetMaxLevel());
  }
  eval_fft_.at(num_slots).AddRequiredRotations(req, min_ks);
}

template <typename word>
void BootContext<word>::ModUpToMax(Ct &res, const Ct &input,
                                   const EvkMap<word> &evk_map) const {
  const int L = this->param_.L_;
  const int alpha = this->param_.alpha_;
  const int degree = this->param_.degree_;
  NPInfo np = this->param_.LevelToNP(-1);
  AssertTrue(input.GetNP() == np, "ModUpToMax: input NP mismatch");
  AssertTrue(!input.HasRx(), "ModUpToMax: input has Rx");
  res.RemoveRx();
  res.ModifyNP(np);
  res.SetNumSlots(input.GetNumSlots());
  res.SetScale(input.GetScale());

  bool sse = this->param_.IsUsingSparseSecretEncapsulation();

  // SSE case
  const Ct *working_ct = &input;
  if (sse) {
    // Dense to sparse key-switch
    const auto &dts_key = evk_map.GetDenseToSparseKey();

    // DtS key-switch
    this->MultKey(res, input, dts_key);
    working_ct = &res;
  }
  // ModUpToMax sequence
  Dv tmp_bx(L * degree);
  int tmp_ax_num_aux = sse ? alpha : 0;
  Dv tmp_ax((L + tmp_ax_num_aux) * degree);

  DvView<word> res_bx_view = res.BxView();
  DvView<word> res_ax_view = res.AxView();
  DvView<word> tmp_bx_view = tmp_bx.View(0);
  DvView<word> tmp_ax_view = tmp_ax.View(tmp_ax_num_aux * degree);

  // TODO(jongmin.kim): We can remove some redundant NTT here.
  // ModUpToMax(bx)
  NPInfo max_level_np = this->param_.LevelToNP(this->param_.max_level_);
  this->ntt_handler_.INTTAndMultConst(res_bx_view, np,
                                      working_ct->BxConstView(),
                                      mod_max_intt_const_.ConstView(0));
  this->elem_handler_.ModUpToMax(tmp_bx_view, res.BxConstView());
  this->ntt_handler_.NTT(tmp_bx_view, max_level_np, tmp_bx.ConstView(0), true);

  // ModUpToMax(ax)
  max_level_np.num_aux_ = tmp_ax_num_aux;
  this->ntt_handler_.INTTAndMultConst(res_ax_view, np,
                                      working_ct->AxConstView(),
                                      mod_max_intt_const_.ConstView(0));
  this->elem_handler_.ModUpToMax(tmp_ax_view, res.AxConstView());
  this->ntt_handler_.NTT(tmp_ax_view, max_level_np,
                         tmp_ax.ConstView(tmp_ax_num_aux * degree), true);

  if (sse) {
    // StD key-switch
    const auto &std_key = evk_map.GetSparseToDenseKey();
    const auto &std_mod_switcher = this->GetStDModSwitchHandler();
    // MultKey
    Ct tmp_std(max_level_np);
    std::vector<DvView<word>> tmp_std_view = tmp_std.ViewVector();
    this->elem_handler_.PMult(tmp_std_view, max_level_np,
                              std_key.ConstViewVector(0),
                              tmp_ax.ConstView(tmp_ax_num_aux * degree));

    // PseudoModUp: tmp_std.bx_ += tmp_bx * p_prod
    DvView<word> tmp_std_bx_view(tmp_std.bx_.data(), L * degree, 0);
    std::vector<DvView<word>> caccum_res{tmp_std_bx_view};
    std::vector<std::vector<DvConstView<word>>> caccum_input;
    caccum_input.push_back(std::vector<DvConstView<word>>{tmp_bx.ConstView(0)});
    caccum_input.push_back(
        std::vector<DvConstView<word>>{tmp_std.BxConstView()});
    max_level_np.num_aux_ = 0;
    this->elem_handler_.CAccum(caccum_res, max_level_np, caccum_input,
                               {this->GetPProd(max_level_np)});
    // ModDown
    res.ModifyNP(max_level_np);
    DvView<word> final_bx_view = res.BxView();
    DvView<word> final_ax_view = res.AxView();
    std_mod_switcher.ModDown(final_bx_view, tmp_std.BxConstView());
    std_mod_switcher.ModDown(final_ax_view, tmp_std.AxConstView());
  } else {
    res.bx_ = std::move(tmp_bx);
    res.ax_ = std::move(tmp_ax);
    res.ModifyNP(max_level_np);
  }
}

template <typename word>
void BootContext<word>::CoeffToSlot(Ct &res, int num_slots, const Ct &input,
                                    const EvkMap<word> &evk_map,
                                    bool min_ks /*= false*/) const {
  eval_fft_.at(num_slots).EvaluateCtS(GetContext(), res, input, evk_map,
                                      min_ks);
}

template <typename word>
void BootContext<word>::SlotToCoeff(Ct &res, int num_slots, const Ct &input,
                                    const EvkMap<word> &evk_map,
                                    bool min_ks /*= false*/) const {
  eval_fft_.at(num_slots).EvaluateStC(GetContext(), res, input, evk_map,
                                      min_ks);
}

template <typename word>
void BootContext<word>::EvaluateMod(Ct &res, const Ct &input,
                                    const Evk &mult_key) const {
  AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");
  this->AssertSameScale(input, eval_mod_->start_scale_);
  eval_mod_->Evaluate(GetContext(), res, input, mult_key);
  this->AssertSameScale(res, eval_mod_->end_scale_);
}

template <typename word>
void BootContext<word>::Boot(Ct &res, const Ct &input,
                             const EvkMap<word> &evk_map, bool min_ks) const {
  int half_degree = this->param_.degree_ / 2;
  int input_num_slots = input.GetNumSlots();
  int num_slots = GetBootEnabledNumSlots(input_num_slots);
  const bool stc_first = boot_param_.stc_first_;
  const bool separate_real_imag = stc_first || num_slots == half_degree;
  AssertTrue(eval_mod_ != nullptr, "EvalMod not prepared");

  Ct main_ct;
  int input_level = this->param_.NPToLevel(input.GetNP());
  const int first_level = boot_param_.GetInputLevel();
  AssertTrue(!stc_first || input_level >= first_level,
             "Boot: insufficient input levels for StC");
  if (input_level > first_level) {
    this->LevelDown(main_ct, input, first_level);
    Boot(res, main_ct, evk_map, min_ks);
    return;
  }

  const Ct *working_ct = &input;
  if (stc_first) {
    this->AssertSameScale(input, this->param_.GetScale(first_level));
    if (input_num_slots != num_slots) {
      this->Copy(main_ct, input);
      main_ct.SetNumSlots(num_slots);
      working_ct = &main_ct;
    }
    SlotToCoeff(main_ct, num_slots, *working_ct, evk_map, min_ks);
    working_ct = &main_ct;
  }

  // Scale up on the base modulus.
  NPInfo min_np = this->param_.LevelToNP(-1);
  AssertTrue(min_np.IsSubsetOf(working_ct->GetNP()), "Boot: Invalid input NP");
  this->MultUnsafe(main_ct, *working_ct, scaleup_const_, -1);

  // 1. ModUpToMax with optional DtS/StD key-switch + Trace
  ModUpToMax(main_ct, main_ct, evk_map);

  // Perform trace
  main_ct.SetNumSlots(half_degree);
  Trace(main_ct, num_slots, (half_degree / num_slots), main_ct, evk_map);
  main_ct.SetNumSlots(num_slots);

  // 2. Perform CtS
  CoeffToSlot(main_ct, num_slots, main_ct, evk_map, min_ks);

  // 3. Extract real/imag part and perform EvalMod
  main_ct.SetScale(eval_mod_->start_scale_);
  if (separate_real_imag) {
    Ct ct_conj;
    this->HConj(ct_conj, main_ct, evk_map.GetConjugationKey());
    // Perform eval mod on real and imag part separately
    this->Add(res, main_ct, ct_conj);
    this->Sub(ct_conj, ct_conj, main_ct);
    this->MultImaginaryUnit(ct_conj, ct_conj);
    EvaluateMod(res, res, evk_map.GetMultiplicationKey());
    EvaluateMod(ct_conj, ct_conj, evk_map.GetMultiplicationKey());
    this->MultImaginaryUnit(ct_conj, ct_conj);
    this->Add(res, res, ct_conj);
  } else {
    // Can merge real and imag part using extra slots
    this->HConjAdd(res, main_ct, main_ct, evk_map.GetConjugationKey());
    EvaluateMod(res, res, evk_map.GetMultiplicationKey());
  }

  if (!stc_first) SlotToCoeff(res, num_slots, res, evk_map, min_ks);

  if (boot_variant_.at(num_slots) == BootVariant::kImaginaryRemoving) {
    // res += HConJ(res)
    this->HConjAdd(res, res, res, evk_map.GetConjugationKey());
  }
  // For kNormal of kMergeTwoReal, no additional operation is needed inside
  // this function. For kMergeTwoReal, extra ops are required after returing.

  // Restore num slots and set scale (just in case)
  res.SetNumSlots(input_num_slots);
  double final_scale = this->param_.GetScale(boot_param_.GetEndLevel());
  res.SetScale(final_scale);
}

template <typename word>
void BootContext<word>::Trace(Ct &res, int start_rot_dist, int num_accum,
                              const Ct &input,
                              const EvkMap<word> &evk_map) const {
  int num_slots = input.GetNumSlots();
  AssertTrue(IsPowOfTwo(num_accum), "Num accum must be power of 2");
  int log_num_accum = Log2Ceil(num_accum);

  if (num_accum == 1) {
    this->Copy(res, input);
    return;
  }

  NPInfo np = input.GetNP();
  AssertTrue(np.num_aux_ == 0, "Trace: Aux primes are not allowed");

  res.RemoveRx();
  res.ModifyNP(np);
  res.SetNumSlots(num_slots);
  res.SetScale(input.GetScale());
  std::vector<DvView<word>> res_view = res.ViewVector();

  Ct tmp;
  for (int i = 0; i < log_num_accum; i++) {
    int rot_idx = (start_rot_dist * (1 << i)) % num_slots;
    if (rot_idx < 0) rot_idx += num_slots;
    const auto &evk = evk_map.GetRotationKey(rot_idx);
    if (i == 0) {
      // res = HRot(input, rot_idx) + input
      this->HRotAdd(res, input, input, evk, rot_idx);
    } else {
      // res += HRot(res, rot_idx)
      this->HRotAdd(res, res, res, evk, rot_idx);
    }
  }
}

template class BootContext<uint32_t>;
template class BootContext<uint64_t>;

}  // namespace cheddar

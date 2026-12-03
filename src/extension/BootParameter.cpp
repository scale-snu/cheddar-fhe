#include "extension/BootParameter.h"

#include <cmath>
#include <limits>
#include <utility>

#include "common/Assert.h"
#include "common/CommonUtils.h"

namespace cheddar {
namespace detail {

std::vector<double> ValidateCoefficients(std::vector<double> coefficients) {
  AssertTrue(coefficients.size() <=
                 static_cast<size_t>(std::numeric_limits<int>::max()),
             "too many mod_coefficients");
  for (double c : coefficients) {
    AssertTrue(std::isfinite(c), "mod_coefficients must be finite");
  }
  // Match EvalPoly's trailing-zero trimming when planning levels and scales.
  while (!coefficients.empty() && coefficients.back() == 0) {
    coefficients.pop_back();
  }
  AssertTrue(coefficients.size() >= 3,
             "mod_coefficients must have effective degree at least 2");
  return coefficients;
}

}  // namespace detail

BootParameter::BootParameter(int max_level, int num_cts_levels,
                             int num_stc_levels,
                             std::vector<double> mod_coefficients,
                             int log_message_ratio, int num_double_angle,
                             int initial_K, bool stc_first)
    : max_level_{max_level},
      num_cts_levels_{num_cts_levels},
      num_stc_levels_{num_stc_levels},
      log_message_ratio_{log_message_ratio},
      mod_coefficients_{
          detail::ValidateCoefficients(std::move(mod_coefficients))},
      num_double_angle_{num_double_angle},
      initial_K_{initial_K},
      stc_first_{stc_first} {
  AssertTrue(max_level_ >= 0, "max_level must be nonnegative");
  AssertTrue(num_cts_levels_ >= 2 && num_stc_levels_ >= 2,
             "CtS and StC each require at least two levels");
  AssertTrue(log_message_ratio_ >= 0 && log_message_ratio_ <= 62,
             "log_message_ratio must be in [0, 62]");
  AssertTrue(num_double_angle_ >= 0 && num_double_angle_ <= 30,
             "num_double_angle must be in [0, 30]");
  AssertTrue(initial_K_ > 0 && initial_K_ <= (std::numeric_limits<int>::max() >>
                                              num_double_angle_),
             "initial_K * 2^num_double_angle must fit a positive int");
  AssertTrue(num_cts_levels_ <= max_level_, "CtS exceeds the available levels");
  AssertTrue(GetNumEvalModLevels() <= GetEvalModStartLevel(),
             "EvalMod exceeds the available levels");
  AssertTrue(GetInputLevel() <= GetEndLevel(),
             "StC exceeds the available levels");
}

void BootParameter::ValidateForContext(int log_degree,
                                       int default_encryption_level) const {
  AssertTrue(log_degree > 0 && log_degree <= 30, "invalid ring log_degree");
  const int application_level = stc_first_ ? GetEndLevel() : GetStCStartLevel();
  AssertTrue(default_encryption_level == application_level,
             "default_encryption_level must match the application chain");
}

int BootParameter::GetNumEvalModLevels() const {
  return Log2Ceil(mod_coefficients_.size()) + num_double_angle_;
}

int BootParameter::GetMaxLevel() const { return max_level_; }
int BootParameter::GetCtSStartLevel() const { return max_level_; }
int BootParameter::GetEvalModStartLevel() const {
  return max_level_ - num_cts_levels_;
}
int BootParameter::GetStCStartLevel() const {
  return stc_first_ ? num_stc_levels_
                    : GetEvalModStartLevel() - GetNumEvalModLevels();
}
int BootParameter::GetStartLevel() const { return max_level_; }
int BootParameter::GetInputLevel() const {
  return stc_first_ ? num_stc_levels_ : 0;
}
int BootParameter::GetEndLevel() const {
  return GetEvalModStartLevel() - GetNumEvalModLevels() -
         (stc_first_ ? 0 : num_stc_levels_);
}

}  // namespace cheddar
#pragma once

#include <vector>

namespace cheddar {

/**
 * @brief A class for storing bootstrapping parameters.
 *
 */
struct BootParameter {
  /**
   * @brief Construct a new BootParameter object
   *
   * @param max_level the maximum level
   * @param num_cts_levels the number of levels for CoeffToSlot (CtS)
   * @param num_stc_levels the number of levels for SlotToCoeff (StC)
   * @param mod_coefficients Chebyshev coefficients in ascending degree order
   * @param log_message_ratio approximately log2(q0 / scale to target at the
   * lowest level). The coefficients must match this input normalization.
   * @param stc_first whether to apply SlotToCoeff before ModRaise
   */
  BootParameter(int max_level, int num_cts_levels, int num_stc_levels,
                std::vector<double> mod_coefficients, int log_message_ratio = 5,
                int num_double_angle = 3, int initial_K = 2,
                bool stc_first = false);

  // Checks dimension, level compatibility, and runtime support before GPU
  // context allocation.
  void ValidateForContext(int log_degree, int default_encryption_level) const;

  const int max_level_;
  const int num_cts_levels_;
  const int num_stc_levels_;

  const int log_message_ratio_;

  // These parameters must describe the same approximation. Validation checks
  // structure and level consumption, not approximation accuracy or security.
  const std::vector<double> mod_coefficients_;
  const int num_double_angle_;
  const int initial_K_;
  const bool stc_first_;

  /**
   * @brief Get the level consumption for EvalMod
   *
   * @return int the number of levels consumed by EvalMod
   */
  int GetNumEvalModLevels() const;

  /**
   * @brief Get the maximum level
   *
   * @return int the maximum level
   */
  int GetMaxLevel() const;

  /**
   * @brief Get the starting level for CoeffToSlot (CtS)
   *
   * @return int the starting level for CoeffToSlot (CtS)
   */
  int GetCtSStartLevel() const;

  /**
   * @brief Get the starting level for EvalMod
   *
   * @return int the starting level for EvalMod
   */
  int GetEvalModStartLevel() const;

  /**
   * @brief Get the starting level for SlotToCoeff (StC)
   *
   * @return int the starting level for SlotToCoeff (StC)
   */
  int GetStCStartLevel() const;

  /**
   * @brief Get the starting level for bootstrapping. Should be the same as
   * GetMaxLevel() and GetCtSStartLevel().
   *
   * @return int the starting level for bootstrapping
   */
  int GetStartLevel() const;

  // Minimum level required on the input ciphertext.
  int GetInputLevel() const;

  /**
   * @brief Get the output level after bootstrapping.
   */
  int GetEndLevel() const;
};

}  // namespace cheddar

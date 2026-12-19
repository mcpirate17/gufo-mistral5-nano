// Row scans and token selection shared by the serving runner and the drivers.
#pragma once

#include <gufo/ext/sampling.hpp>

#include <limits>
#include <vector>

namespace gufo::models::mistral5_nano {

// One pass over a logit row: its largest value (NaN ignored) and whether it
// holds a NaN or +inf.
struct RowScan {
  float maximum{-std::numeric_limits<float>::infinity()};
  bool nonfinite{false};
};

RowScan ScanRow(const std::vector<float>& row);

// The token the sampler draws from `logits`; see select.cpp for when it is
// given only the tokens min-p can keep.
sampling::TokenId SelectToken(const std::vector<float>& logits,
                              sampling::SamplerState& sampler);

}  // namespace gufo::models::mistral5_nano

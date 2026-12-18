// Code point classes for the `tekken-num3` pre-tokenizer, as llama.cpp sees
// them (see tools/tokenizer/gen_unicode_classes.cpp).
#ifndef MISTRAL5_NANO_UNICODE_CLASSES_HPP_
#define MISTRAL5_NANO_UNICODE_CLASSES_HPP_

#include <cstddef>
#include <cstdint>

namespace gufo::models::mistral5_nano::text {

enum CharClass : std::uint8_t {
  kOther = 0,
  kLetter = 1,
  kNumber = 2,
  kMark = 3,
  kSpace = 4,
};

struct ClassRun {
  std::uint32_t first;
  std::uint8_t cls;
};

extern const ClassRun kClassRuns[];
extern const std::size_t kClassRunCount;

/// Class of `cpt`; `kOther` beyond U+10FFFF.
[[nodiscard]] CharClass ClassOf(std::uint32_t cpt) noexcept;

}  // namespace gufo::models::mistral5_nano::text

#endif  // MISTRAL5_NANO_UNICODE_CLASSES_HPP_

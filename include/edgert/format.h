// format.h - reading and writing .ert model files.
//
// File layout (all little-endian):
//
//   +--------------------------------------------------------------+
//   | magic "EDGERT\0\1" | version u32 | flags u32                  |
//   | values:  count, then per value: name, dtype, shape,          |
//   |          constant flag, quant params, data offset + size     |
//   | nodes:   count, then per node: op, name, inputs, outputs,    |
//   |          attributes                                          |
//   | graph inputs, graph outputs                                  |
//   +---- padding to a 64-byte boundary ---------------------------+
//   | weight blob: every constant's bytes, each 64-byte aligned    |
//   +--------------------------------------------------------------+
//
// The loader memory-maps the file, so weights are never copied: a constant
// Tensor simply points into the mapping. The OS pages weights in lazily and
// can share them between processes. Because the mapping is page-aligned and
// every offset is a multiple of 64, every weight pointer is 64-byte aligned.
#pragma once

#include <string>

#include "edgert/graph.h"

namespace edgert {

inline constexpr char kErtMagic[8] = {'E', 'D', 'G', 'E', 'R', 'T', '\0', '\1'};
inline constexpr std::uint32_t kErtVersion = 1;

Graph load_model(const std::string& path);
void save_model(const Graph& g, const std::string& path);

// Raw float32 little-endian files (what converter/ writes for test vectors).
Tensor load_raw_f32(const std::string& path, Shape shape);
void save_raw_f32(const Tensor& t, const std::string& path);

}  // namespace edgert

#include <gtest/gtest.h>

#include <cstdint>

#include "edgert/tensor.h"

using namespace edgert;

TEST(Tensor, AllocateIsAlignedAndZeroed) {
  Tensor t = Tensor::allocate(DType::kFloat32, {2, 3, 5});
  EXPECT_EQ(t.numel(), 30);
  EXPECT_EQ(t.nbytes(), 120u);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(t.raw()) % kAlignment, 0u);
  for (int i = 0; i < 30; ++i) EXPECT_EQ(t.data<float>()[i], 0.0f);
}

TEST(Tensor, WrongDtypeAccessThrows) {
  Tensor t = Tensor::allocate(DType::kInt8, {4});
  EXPECT_THROW((void)t.data<float>(), Error);
  EXPECT_NO_THROW((void)t.data<std::int8_t>());
}

TEST(Tensor, ReshapeSharesBytes) {
  Tensor t = Tensor::allocate(DType::kFloat32, {2, 6});
  Tensor r = t.reshaped({3, 4});
  EXPECT_EQ(r.raw(), t.raw());  // same memory, new descriptor
  EXPECT_THROW((void)t.reshaped({5}), Error);
}

TEST(Tensor, CopyIsShallowAndKeepsMemoryAlive) {
  Tensor copy;
  {
    Tensor t = Tensor::allocate(DType::kFloat32, {4});
    t.data<float>()[0] = 42.0f;
    copy = t;  // shares the shared_ptr<AlignedBuffer>
  }            // t is gone, but the buffer is still owned by `copy`
  EXPECT_EQ(copy.data<float>()[0], 42.0f);
}

TEST(AlignedBuffer, MoveTransfersOwnership) {
  AlignedBuffer a(100);
  std::byte* p = a.data();
  AlignedBuffer b(std::move(a));
  EXPECT_EQ(b.data(), p);
  EXPECT_EQ(a.data(), nullptr);  // NOLINT: moved-from state is defined here
  EXPECT_EQ(b.size(), 100u);
}

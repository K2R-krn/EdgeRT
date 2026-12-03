#include "edgert/format.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <memory>

namespace edgert {

namespace {

// ---------------------------------------------------------------- mmap RAII
// Owns one read-only mapping. Constant tensors hold a shared_ptr to it, so the
// file stays mapped exactly as long as any weight is still in use.
class MappedFile {
 public:
  explicit MappedFile(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    EDGERT_CHECK(fd >= 0, "cannot open model file '" << path << "'");
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      EDGERT_CHECK(false, "cannot stat '" << path << "'");
    }
    size_ = static_cast<std::size_t>(st.st_size);
    void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);  // the mapping stays valid after the descriptor is closed
    EDGERT_CHECK(p != MAP_FAILED, "mmap failed for '" << path << "'");
    data_ = static_cast<std::byte*>(p);
  }
  ~MappedFile() {
    if (data_) ::munmap(data_, size_);
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

// ---------------------------------------------------------------- reading
class Reader {
 public:
  Reader(const std::byte* p, std::size_t n) : p_(p), end_(p + n) {}

  template <typename T>
  T get() {
    EDGERT_CHECK(p_ + sizeof(T) <= end_, "model file is truncated");
    T v;
    std::memcpy(&v, p_, sizeof(T));  // memcpy: the header is not aligned
    p_ += sizeof(T);
    return v;
  }
  std::string str() {
    const auto n = get<std::uint32_t>();
    EDGERT_CHECK(p_ + n <= end_, "model file is truncated (string)");
    std::string s(reinterpret_cast<const char*>(p_), n);
    p_ += n;
    return s;
  }
  template <typename T>
  std::vector<T> vec() {
    const auto n = get<std::uint32_t>();
    std::vector<T> v(n);
    for (auto& x : v) x = get<T>();
    return v;
  }

 private:
  const std::byte* p_;
  const std::byte* end_;
};

enum AttrKind : std::uint8_t { kInt = 0, kFloat = 1, kInts = 2, kFloats = 3, kString = 4 };

// ---------------------------------------------------------------- writing
class Writer {
 public:
  template <typename T>
  void put(T v) {
    const auto* b = reinterpret_cast<const std::uint8_t*>(&v);
    buf_.insert(buf_.end(), b, b + sizeof(T));
  }
  void str(const std::string& s) {
    put(static_cast<std::uint32_t>(s.size()));
    buf_.insert(buf_.end(), s.begin(), s.end());
  }
  template <typename T>
  void vec(const std::vector<T>& v) {
    put(static_cast<std::uint32_t>(v.size()));
    for (const auto& x : v) put(x);
  }
  std::vector<std::uint8_t>& bytes() { return buf_; }

 private:
  std::vector<std::uint8_t> buf_;
};

void write_header(Writer& w, const Graph& g, const std::vector<std::uint64_t>& offsets) {
  w.bytes().insert(w.bytes().end(), kErtMagic, kErtMagic + 8);
  w.put(kErtVersion);
  w.put(std::uint32_t{0});
  w.put(static_cast<std::uint32_t>(g.values.size()));
  for (std::size_t i = 0; i < g.values.size(); ++i) {
    const Value& v = g.values[i];
    w.str(v.name);
    w.put(static_cast<std::uint8_t>(v.dtype));
    w.put(static_cast<std::uint8_t>(v.shape.size()));
    for (auto d : v.shape) w.put(d);
    w.put(static_cast<std::uint8_t>(v.constant));
    w.vec(v.quant.scales);
    w.vec(v.quant.zero_points);
    w.put(v.quant.axis);
    w.put(offsets[i]);
    w.put(static_cast<std::uint64_t>(v.constant ? v.data.nbytes() : 0));
  }
  w.put(static_cast<std::uint32_t>(g.nodes.size()));
  for (const Node& n : g.nodes) {
    w.str(n.op);
    w.str(n.name);
    w.vec(n.inputs);
    w.vec(n.outputs);
    w.put(static_cast<std::uint32_t>(n.attrs.items().size()));
    for (const auto& [key, val] : n.attrs.items()) {
      w.str(key);
      std::visit(
          [&](const auto& x) {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, std::int64_t>) w.put(kInt), w.put(x);
            else if constexpr (std::is_same_v<T, float>) w.put(kFloat), w.put(x);
            else if constexpr (std::is_same_v<T, std::vector<std::int64_t>>) w.put(kInts), w.vec(x);
            else if constexpr (std::is_same_v<T, std::vector<float>>) w.put(kFloats), w.vec(x);
            else w.put(kString), w.str(x);
          },
          val);
    }
  }
  w.vec(g.inputs);
  w.vec(g.outputs);
}

}  // namespace

Graph load_model(const std::string& path) {
  auto file = std::make_shared<MappedFile>(path);
  EDGERT_CHECK(file->size() >= 16 && std::memcmp(file->data(), kErtMagic, 8) == 0,
               "'" << path << "' is not an .ert model file");
  Reader r(file->data() + 8, file->size() - 8);
  const auto version = r.get<std::uint32_t>();
  EDGERT_CHECK(version == kErtVersion, "unsupported .ert version " << version);
  (void)r.get<std::uint32_t>();  // flags, reserved

  Graph g;
  const auto nv = r.get<std::uint32_t>();
  g.values.resize(nv);
  for (auto& v : g.values) {
    v.name = r.str();
    v.dtype = static_cast<DType>(r.get<std::uint8_t>());
    const auto rank = r.get<std::uint8_t>();
    v.shape.resize(rank);
    for (auto& d : v.shape) d = r.get<std::int64_t>();
    v.constant = r.get<std::uint8_t>() != 0;
    v.quant.scales = r.vec<float>();
    v.quant.zero_points = r.vec<std::int32_t>();
    v.quant.axis = r.get<std::int32_t>();
    const auto offset = r.get<std::uint64_t>();
    const auto nbytes = r.get<std::uint64_t>();
    if (v.constant) {
      EDGERT_CHECK(offset + nbytes <= file->size(), "constant " << v.name << " is out of bounds");
      EDGERT_CHECK(nbytes == num_elements(v.shape) * dtype_size(v.dtype),
                   "constant " << v.name << " has wrong byte size");
      // Zero-copy: the tensor points straight into the mapped file.
      auto* ptr = const_cast<std::byte*>(file->data() + offset);
      v.data = Tensor::view(v.dtype, v.shape, ptr, file);
    }
  }
  const auto nn = r.get<std::uint32_t>();
  g.nodes.resize(nn);
  for (auto& n : g.nodes) {
    n.op = r.str();
    n.name = r.str();
    n.inputs = r.vec<std::int32_t>();
    n.outputs = r.vec<std::int32_t>();
    const auto na = r.get<std::uint32_t>();
    for (std::uint32_t a = 0; a < na; ++a) {
      std::string key = r.str();
      switch (r.get<std::uint8_t>()) {
        case kInt: n.attrs.set(key, r.get<std::int64_t>()); break;
        case kFloat: n.attrs.set(key, r.get<float>()); break;
        case kInts: n.attrs.set(key, r.vec<std::int64_t>()); break;
        case kFloats: n.attrs.set(key, r.vec<float>()); break;
        case kString: n.attrs.set(key, r.str()); break;
        default: EDGERT_CHECK(false, "unknown attribute kind in " << n.name);
      }
    }
  }
  g.inputs = r.vec<std::int32_t>();
  g.outputs = r.vec<std::int32_t>();
  g.validate();
  return g;
}

void save_model(const Graph& g, const std::string& path) {
  // Pass 1: header size with dummy offsets (offsets are fixed-width, so the
  // size does not depend on their values). Pass 2: real offsets.
  std::vector<std::uint64_t> offsets(g.values.size(), 0);
  Writer probe;
  write_header(probe, g, offsets);
  std::uint64_t cursor = align_up(probe.bytes().size());
  for (std::size_t i = 0; i < g.values.size(); ++i)
    if (g.values[i].constant) {
      offsets[i] = cursor;
      cursor = align_up(cursor + g.values[i].data.nbytes());
    }
  Writer w;
  write_header(w, g, offsets);

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  EDGERT_CHECK(out, "cannot write '" << path << "'");
  auto& hdr = w.bytes();
  hdr.resize(align_up(hdr.size()), 0);
  out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  for (std::size_t i = 0; i < g.values.size(); ++i) {
    if (!g.values[i].constant) continue;
    const Tensor& t = g.values[i].data;
    out.write(static_cast<const char*>(t.raw()), static_cast<std::streamsize>(t.nbytes()));
    const auto pad = align_up(t.nbytes()) - t.nbytes();
    static const char zeros[kAlignment] = {};
    out.write(zeros, static_cast<std::streamsize>(pad));
  }
  EDGERT_CHECK(out.good(), "error while writing '" << path << "'");
}

Tensor load_raw_f32(const std::string& path, Shape shape) {
  Tensor t = Tensor::allocate(DType::kFloat32, std::move(shape));
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  EDGERT_CHECK(in, "cannot open '" << path << "'");
  const auto size = static_cast<std::size_t>(in.tellg());
  EDGERT_CHECK(size == t.nbytes(), "'" << path << "' has " << size << " bytes, expected "
                                       << t.nbytes() << " for shape " << shape_str(t.shape()));
  in.seekg(0);
  in.read(static_cast<char*>(t.raw()), static_cast<std::streamsize>(size));
  return t;
}

void save_raw_f32(const Tensor& t, const std::string& path) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  EDGERT_CHECK(out, "cannot write '" << path << "'");
  out.write(static_cast<const char*>(t.raw()), static_cast<std::streamsize>(t.nbytes()));
}

}  // namespace edgert

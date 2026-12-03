#include "edgert/common.h"

namespace edgert::detail {

void fail(const char* file, int line, const std::string& msg) {
  std::ostringstream oss;
  oss << file << ":" << line << ": " << msg;
  throw Error(oss.str());
}

}  // namespace edgert::detail

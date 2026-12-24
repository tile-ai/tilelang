// Host-only regression probe. Compile with assertions enabled and link
// libtilelang, libtvm_compiler, libtvm_runtime and libtvm_ffi.
#ifdef NDEBUG
#error Enable assertions for this probe
#endif
#include "ascend/layout/ascend_layouts.h"
#include <algorithm>
#include <set>
#include <stdexcept>
#include <tvm/arith/analyzer.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <vector>
using namespace tvm::tl;
#include <cassert>
#include <iostream>
using namespace tvm;
using namespace tvm::tirx;
using ffi::Any;
using ffi::Array;
using ffi::Map;
using ffi::String;

const auto i32 = DataType::Int(32);

int64_t value(PrimExpr e, Map<Var, PrimExpr> m = {}) {
  auto v = arith::Analyzer().Simplify(Substitute(e, m));
  assert(v.as<IntImmNode>());
  return v.as<IntImmNode>()->value;
}

template <class F> void rejects(F f, std::string why) {
  try {
    f();
  } catch (const ffi::Error &e) {
    if (e.kind() == "ValueError" &&
        std::string(e.what()).find(why) != std::string::npos)
      return;
    throw;
  }
  throw std::runtime_error("expected ValueError: " + why);
}

void slices() {
  auto fn = ffi::Function::GetGlobalRequired("tl.make_strided_slice");
  auto view = [&](Buffer b, Layout l, Array<Range> r) {
    return fn(b, l, r).cast<Buffer>();
  };
  auto R = [](int a, int e) { return Range::FromMinExtent(a, e); };
  auto nz16 =
      MakeAscendMajorKLayout(decl_buffer({32, 32}, DataType::Float(16)));
  auto phys16 = decl_buffer({2, 2, 16, 16}, DataType::Float(16));
  rejects(
      [&] {
        auto wrong = view(phys16, nz16, {R(0, 16), R(8, 16)});
        std::cout << "unexpected view: " << wrong->shape
                  << " offset=" << wrong->elem_offset << std::endl;
      },
      "volume");
  rejects([&] { view(phys16, nz16, {R(8, 16), R(8, 16)}); }, "volume");
  Buffer malformed = phys16;
  malformed.CopyOnWrite()->strides = {1};
  rejects([&] { view(malformed, nz16, {R(0, 16), R(0, 16)}); }, "rank");
  // Exhaust every nonempty interval on each axis of a two-by-two tile.
  int ok = 0, bad = 0;
  for (int bits : {8, 16, 32})
    for (bool padded : {false, true}) {
      int c = 256 / bits;
      auto dt = DataType::Int(bits);
      if (bits != 8)
        dt = DataType::Float(bits);
      auto nz = MakeAscendMajorKLayout(decl_buffer({32, 2 * c}, dt));
      auto b = decl_buffer({2, 2, 16, c}, dt);
      int p = c + int(padded) * 3, q = 16 * p + int(padded) * 5,
          t = 2 * q + int(padded) * 11;
      auto strides = padded ? Array<PrimExpr>{t, q, p, 1} : Array<PrimExpr>{};
      Buffer phys(b->data, dt, b->shape, strides,
                  IntImm(DataType::Int(64), 123), b->name, 64, 1,
                  b->buffer_type);
      auto addr = [&](int i, int j) {
        return 123 + j / c * t + i / 16 * q + i % 16 * p + j % c;
      };
      for (int axis : {0, 1}) {
        int limit = axis ? 2 * c : 32;
        for (int lo = 0; lo < limit; lo++)
          for (int hi = lo + 1; hi <= limit; hi++) {
            int r = axis ? 0 : lo, h = axis ? 16 : hi - lo, col = axis ? lo : 0,
                w = axis ? hi - lo : c;
            Array<Range> region{R(r, h), R(col, w)};
            std::set<int> want;
            for (int i = r; i < r + h; i++)
              for (int j = col; j < col + w; j++)
                want.insert(addr(i, j));
            int f = axis ? c : 16;
            if (lo / f != (hi - 1) / f && (lo % f || hi % f)) {
              rejects([&] { view(phys, nz, region); }, "volume");
              bad++;
              continue;
            }
            Buffer v = view(phys, nz, region);
            assert(v->data.same_as(b->data) && v->dtype == dt &&
                   value(v->elem_offset) == addr(r, col));
            std::set<int> got{addr(r, col)};
            int expected[] = {t, q, p, 1};
            int shape[] = {(col + w - 1) / c - col / c + 1,
                           (r + h - 1) / 16 - r / 16 + 1, std::min(h, 16),
                           std::min(w, c)};
            assert(v->strides.size() == 4 && v->shape.size() == 4);
            for (int d = 0; d < 4; d++) {
              int stride = value(v->strides[d]), len = value(v->shape[d]);
              assert(stride == expected[d] && len == shape[d]);
              auto prior = got;
              for (int k = 1; k < len; k++)
                for (int x : prior)
                  got.insert(x + stride * k);
            }
            assert(got == want);
            ok++;
          }
      }
    }
  auto [i, j] = MakeLayoutVars<2>();
  Layout rev({4}, {i}, {3 - i}), alias({4}, {i}, {floordiv(i, 2) * 3});
  auto buf = decl_buffer({4});
  rejects([&] { view(buf, rev, {R(1, 2)}); }, "origin");
  rejects([&] { view(buf, alias, {R(0, 4)}); }, "injective");
  rejects([&] { view(buf, rev, {}); }, "rank");
  rejects([&] { view(decl_buffer({1, 4}), rev, {R(0, 4)}); }, "rank");
  rejects([&] { view(buf, rev, {R(0, 0)}); }, "nonempty");
  rejects([&] { view(buf, rev, {R(3, 2)}); }, "in-bounds");
  Var x("offset", DataType::Int(64)), y("y", i32);
  rejects([&] { view(buf, rev, {Range::FromMinExtent(y, 2)}); }, "in-bounds");
  auto b = decl_buffer({4, 8});
  Buffer physical(b->data, b->dtype, b->shape, {16, 1}, x, b->name, 64, 1,
                  b->buffer_type);
  auto first =
      view(physical, Layout({8, 4}, {i, j}, {j, i}), {R(2, 4), R(1, 2)});
  auto second = view(first, Layout({2, 4}, {i, j}, {i, j}), {R(1, 1), R(1, 2)});
  assert(value(first->elem_offset - x) == 18 &&
         value(second->elem_offset - x) == 35);
  std::cout << "#5269 PASS FFI NZ exact address sets=" << ok
            << " rejected cross-fractal=" << bad
            << " other rejection checks=10 nested symbolic base=PASS\n";
}

int main() { slices(); }

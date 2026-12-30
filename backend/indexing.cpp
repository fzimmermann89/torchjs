// Integer indexing, included at the end of aten.cpp to share its helpers.
// Coordinates become i32 element offsets into the strided storage, so no
// operand is copied to make it contiguous. All kernels then see one shape.
namespace {
// clang-format off
EM_JS(double,indexFact,(const Layout* x,double size,int kind,double value),{
 return globalThis.torchGPU.indexFact(HEAP32,x,size,kind,value);
});
// clang-format on

// View the storage as 32 or 64 bit words. Layout has no int32 kind, and longs
// would otherwise gain a trailing axis in JS. The kernels only move the bits.
Tensor words(const Tensor& x, at::IntArrayRef sizes, at::IntArrayRef strides) {
  TORCH_CHECK(!x.is_conj() && !x.is_neg(), "Expected resolved storage");
  auto dtype = x.scalar_type();
  if (dtype == at::kInt) dtype = at::kFloat;
  if (dtype == at::kLong) dtype = at::kComplexFloat;
  auto out = at::detail::make_tensor<c10::TensorImpl>(
      c10::Storage(x.storage()), c10::DispatchKeySet(gpuKey),
      c10::scalarTypeToTypeMeta(dtype));
  out.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides,
                                                   x.storage_offset());
  return out;
}
Tensor words(const Tensor& x) { return words(x, x.sizes(), x.strides()); }

void indexKernel(const char* name, const Tensor& x, const Tensor& y,
                 const Tensor& dst, double scalar = 0, double alpha = 1,
                 const std::vector<int32_t>& dims = {}) {
  Layout input(x), output(dst);
  std::optional<Layout> other;
  if (y.defined()) other.emplace(y);
  TORCH_CHECK(dispatch(name, &input, other ? &*other : nullptr, &output, scalar,
                       alpha, dims.data(), dims.size()),
              "WebGPU ", name, " failed");
}

Tensor resolved(const Tensor& x) {
  return x.numel() ? x.resolve_conj().resolve_neg() : x;
}
Tensor vectorized(const Tensor& x) { return x.dim() ? x : x.unsqueeze(0); }
int64_t indexAxis(int64_t dim, const Tensor& x) {
  TORCH_CHECK_INDEX(dim >= -x.dim() && dim < x.dim(),
                    "Dimension out of range: ", dim);
  return dim < 0 ? dim + x.dim() : dim;
}

struct Coordinate {
  Tensor index;
  int64_t axis;
  bool checked = false;
};

// All unchecked coordinates share one flag and thus one readback. JS remembers
// valid indices per storage until the next write through any alias.
void checkBounds(const Tensor& x, std::vector<Coordinate>& coords,
                 bool negative) {
  std::vector<Coordinate*> pending;
  Tensor flag;
  for (auto& c : coords) {
    TORCH_CHECK_INDEX(
        c.index.scalar_type() == at::kLong || c.index.scalar_type() == at::kInt,
        "Expected int32 or int64 indices");
    if (c.checked || !c.index.numel()) continue;
    Layout layout(words(c.index));
    const auto size = x.size(c.axis);
    if (indexFact(&layout, size, negative, -1) >= 0) continue;
    if (!flag.defined()) flag = allocate({}, at::kBool).zero_();
    indexKernel("indexBounds", words(c.index), {}, flag, size, negative);
    pending.push_back(&c);
  }
  if (pending.empty()) return;
  TORCH_CHECK_INDEX(!flag.item<bool>(), "Index out of range");
  for (auto* c : pending) {
    Layout layout(words(c->index));
    indexFact(&layout, x.size(c->axis), negative, 1);
  }
}

// `shape` is the common shape of the selected window and its source values.
// The indexed axes of the tensor have stride zero, `offsets` covers them.
struct Selection {
  Shape shape, strides;
  Tensor offsets;
  Tensor window(const Tensor& x) const { return words(x, shape, strides); }
};

// Sum the wrapped coordinates times their strides and place the block of
// shape `block` at the axis `position` of the selection.
void setOffsets(Selection& out, const Tensor& x,
                const std::vector<Coordinate>& coords, const Shape& block,
                int64_t position) {
  if (!c10::multiply_integers(out.shape)) return;
  TORCH_CHECK(x.storage().nbytes() / x.element_size() <= INT32_MAX &&
                  c10::multiply_integers(out.shape) < INT32_MAX,
              "WebGPU indexing exceeds int32 offsets");
  auto offsets = allocate(block, at::kInt);
  for (size_t k = 0; k < coords.size(); ++k)
    indexKernel("indexOffset", words(coords[k].index.expand(block)), {},
                words(offsets), x.stride(coords[k].axis),
                x.size(coords[k].axis), {k == 0});
  Shape strides(out.shape.size(), 0);
  std::copy(offsets.strides().begin(), offsets.strides().end(),
            strides.begin() + position);
  out.offsets = words(offsets, out.shape, strides);
}

// One index per element of `index`, as in gather and scatter.
Selection elementwise(const Tensor& x, int64_t dim, const Tensor& index) {
  TORCH_CHECK(index.device() == x.device() && index.dim() == x.dim(),
              "Expected indices of the same rank and device");
  std::vector<Coordinate> coords{{index, dim}};
  checkBounds(x, coords, false);
  Selection out{index.sizes().vec(), x.strides().vec()};
  for (int64_t d = 0; d < x.dim(); ++d)
    TORCH_CHECK(d == dim || index.size(d) <= x.size(d),
                "Index shape exceeds the tensor along dimension ", d);
  out.strides[dim] = 0;
  setOffsets(out, x, coords, out.shape, 0);
  return out;
}

// One index per slice, as in index_select and index_add.
Selection slices(const Tensor& x, int64_t dim, const Tensor& index) {
  TORCH_CHECK(index.device() == x.device() && index.dim() == 1,
              "Expected a vector of indices on the same device");
  std::vector<Coordinate> coords{{index, dim}};
  checkBounds(x, coords, false);
  Selection out{x.sizes().vec(), x.strides().vec()};
  out.shape[dim] = index.numel();
  out.strides[dim] = 0;
  setOffsets(out, x, coords, {index.numel()}, dim);
  return out;
}

Tensor nonzero(const Tensor& input) {
  const auto rank = input.dim(), n = input.numel();
  if (!n) return allocate({0, rank}, at::kLong);
  TORCH_CHECK(n < INT32_MAX, "Mask exceeds int32 offsets");
  auto mask = input.to(at::kBool);
  // Exclusive prefix sum. Its last entry is the number of true elements.
  auto positions = allocate({n + 1}, at::kInt);
  indexKernel("indexScan", mask.contiguous(), {}, words(positions));
  Layout layout(mask);
  auto count = int64_t(indexFact(&layout, 0, 2, -1));
  if (count < 0) {
    count = positions.narrow(0, n, 1).item<int32_t>();
    indexFact(&layout, 0, 2, count);
  }
  auto out = allocate({count, rank}, at::kLong);
  if (out.numel())
    indexKernel("indexNonzero", words(positions), {}, words(out), n, 1,
                {input.sizes().begin(), input.sizes().end()});
  return out;
}

using Indices = c10::List<std::optional<Tensor>>;
Selection advanced(const Tensor& x, const Indices& indices) {
  std::vector<Coordinate> coords;
  int64_t axis = 0;
  for (std::optional<Tensor> item : indices) {
    if (!item || !item->defined()) {
      ++axis;
      continue;
    }
    auto index = *item;
    const bool host = index.device().is_cpu();
    TORCH_CHECK(host || index.device() == x.device(),
                "Expected indices on the CPU or the indexed device");
    if (index.scalar_type() == at::kByte) {
      TORCH_WARN(
          "indexing with dtype torch.uint8 is deprecated, use torch.bool "
          "instead");
      index = index.to(at::kBool);
    }
    if (index.scalar_type() == at::kBool) {
      TORCH_CHECK_INDEX(index.dim() && axis + index.dim() <= x.dim(),
                        "Too many indices for tensor of dimension ", x.dim());
      for (int64_t d = 0; d < index.dim(); ++d)
        TORCH_CHECK_INDEX(index.size(d) == x.size(axis + d),
                          "Mask shape does not match indexed dimensions");
      auto found = host ? index.nonzero().to(x.device()) : nonzero(index);
      for (int64_t d = 0; d < index.dim(); ++d)
        coords.push_back({found.select(1, d), axis++, true});
      continue;
    }
    TORCH_CHECK_INDEX(axis < x.dim(),
                      "Too many indices for tensor of dimension ", x.dim());
    // Indices still on the host are checked there, without a readback.
    if (host) {
      index = index.to(at::kLong);
      if (index.numel())
        TORCH_CHECK_INDEX(index.min().item<int64_t>() >= -x.size(axis) &&
                              index.max().item<int64_t>() < x.size(axis),
                          "Index out of range for dimension ", axis);
      index = index.to(x.device());
    }
    coords.push_back({index, axis++, host});
  }
  TORCH_CHECK_INDEX(!coords.empty(), "Expected at least one index tensor");
  Shape block;
  for (auto& c : coords) {
    auto sizes = c.index.sizes().vec();
    for (size_t i = 1; i <= std::min(block.size(), sizes.size()); ++i) {
      auto a = block[block.size() - i], b = sizes[sizes.size() - i];
      TORCH_CHECK_INDEX(a == b || a == 1 || b == 1,
                        "Index shapes cannot be broadcast");
    }
    block = broadcast(block, sizes);
  }
  checkBounds(x, coords, true);

  // Adjacent indices keep their place, separated ones move to the front.
  const auto first = coords.front().axis;
  const bool adjacent =
      coords.back().axis - first + 1 == int64_t(coords.size());
  const auto position = adjacent ? first : 0;
  Selection out;
  size_t next = 0;
  for (int64_t d = 0; d < x.dim(); ++d) {
    if (next < coords.size() && coords[next].axis == d) {
      ++next;
      continue;
    }
    out.shape.push_back(x.size(d));
    out.strides.push_back(x.stride(d));
  }
  out.shape.insert(out.shape.begin() + position, block.begin(), block.end());
  out.strides.insert(out.strides.begin() + position, block.size(), 0);
  setOffsets(out, x, coords, block, position);
  return out;
}

Tensor readSelection(const Tensor& x, const Selection& sel) {
  auto out = allocate(sel.shape, x.scalar_type());
  if (out.numel())
    indexKernel("indexRead", sel.window(x), sel.offsets, words(out));
  return out;
}
// Repeated overwrites keep the last value in logical order, as on the CPU.
void writeSelection(const Tensor& x, const Selection& sel, Tensor values,
                    bool accumulate) {
  TORCH_CHECK(
      values.scalar_type() == x.scalar_type() && values.device() == x.device(),
      "Expected values of the same dtype and device");
  TORCH_CHECK(!accumulate || x.scalar_type() != at::kBool,
              "Cannot accumulate boolean values");
  if (!c10::multiply_integers(sel.shape)) return;
  at::assert_no_internal_overlap(x);
  values = resolved(values);
  if (values.is_alias_of(x)) values = values.clone();
  values = values.expand(sel.shape);
  const int kind = x.scalar_type() == at::kLong  ? 1
                   : x.scalar_type() == at::kInt ? 2
                                                 : 0;
  indexKernel(accumulate ? "indexAdd" : "indexWrite", words(values),
              sel.offsets, sel.window(x), kind);
}
// Only the leading corner of the source with the shape of the index is used.
Tensor corner(const Tensor& src, const Tensor& index) {
  TORCH_CHECK(src.dim() == index.dim(), "Expected indices of the source rank");
  auto out = src;
  for (int64_t d = 0; d < src.dim(); ++d) {
    TORCH_CHECK(index.size(d) <= src.size(d), "Index shape exceeds the source");
    out = out.narrow(d, 0, index.size(d));
  }
  return out;
}
Tensor hostScalar(const Tensor& x, const at::Scalar& value) {
  return Tensor(at::detail::empty_cpu({}, x.scalar_type()))
      .fill_(value)
      .to(x.device());
}
Tensor duplicate(const Tensor& x) {
  return x.numel() ? x.clone() : allocate(x.sizes(), x.scalar_type());
}

Tensor indexGet(const Tensor& self, const Indices& indices) {
  if (c10::isReducedFloatingType(self.scalar_type()))
    return indexGet(self.to(at::kFloat), indices).to(self.scalar_type());
  auto x = resolved(self);
  return readSelection(x, advanced(x, indices));
}
Tensor& indexPut(Tensor& self, const Indices& indices, const Tensor& values,
                 bool accumulate, bool) {
  if (c10::isReducedFloatingType(self.scalar_type())) {
    auto out = self.to(at::kFloat);
    indexPut(out, indices, values.to(at::kFloat), accumulate, false);
    return self.copy_(out);
  }
  auto src = values.device().is_cpu() && !values.dim()
                 ? values.to(self.device())
                 : values;
  writeSelection(self, advanced(self, indices), src, accumulate);
  return self;
}
Tensor indexSelect(const Tensor& self, int64_t dim, const Tensor& index) {
  if (c10::isReducedFloatingType(self.scalar_type()))
    return indexSelect(self.to(at::kFloat), dim, index).to(self.scalar_type());
  auto x = vectorized(resolved(self));
  auto out = readSelection(x, slices(x, indexAxis(dim, x), vectorized(index)));
  return self.dim() ? out : out.reshape({});
}
Tensor gatherElements(const Tensor& self, int64_t dim, const Tensor& index,
                      bool) {
  if (c10::isReducedFloatingType(self.scalar_type()))
    return gatherElements(self.to(at::kFloat), dim, index, false)
        .to(self.scalar_type());
  auto x = vectorized(resolved(self));
  auto sel = elementwise(x, indexAxis(dim, x), vectorized(index));
  return readSelection(x, sel).reshape(index.sizes());
}
Tensor& indexAddInto(Tensor& self, int64_t dim, const Tensor& index,
                     const Tensor& source, const at::Scalar& alpha) {
  if (c10::isReducedFloatingType(self.scalar_type())) {
    auto out = self.to(at::kFloat);
    indexAddInto(out, dim, index, source.to(at::kFloat), alpha);
    return self.copy_(out);
  }
  auto x = vectorized(self);
  auto sel = slices(x, indexAxis(dim, x), vectorized(index));
  auto src = vectorized(source);
  TORCH_CHECK(src.sizes() == sel.shape,
              "Source shape does not match the index");
  if (src.numel() && !alpha.equal(1)) src = src.mul(alpha);
  writeSelection(x, sel, src, true);
  return self;
}
Tensor indexAddCopy(const Tensor& self, int64_t dim, const Tensor& index,
                    const Tensor& source, const at::Scalar& alpha) {
  auto out = duplicate(self);
  return indexAddInto(out, dim, index, source, alpha);
}

template <bool add>
Tensor& scatterInto(Tensor& self, int64_t dim, const Tensor& index,
                    const Tensor& src) {
  auto x = vectorized(self), idx = vectorized(index);
  auto values = corner(vectorized(src), idx);
  writeSelection(x, elementwise(x, indexAxis(dim, x), idx), values, add);
  return self;
}
template <bool add>
Tensor scatterCopy(const Tensor& self, int64_t dim, const Tensor& index,
                   const Tensor& src) {
  auto out = duplicate(self);
  return scatterInto<add>(out, dim, index, src);
}
Tensor& scatterValueInto(Tensor& self, int64_t dim, const Tensor& index,
                         const at::Scalar& value) {
  auto x = vectorized(self);
  writeSelection(x, elementwise(x, indexAxis(dim, x), vectorized(index)),
                 hostScalar(x, value), false);
  return self;
}
Tensor scatterValueCopy(const Tensor& self, int64_t dim, const Tensor& index,
                        const at::Scalar& value) {
  auto out = duplicate(self);
  return scatterValueInto(out, dim, index, value);
}
Tensor& scatterReduceInto(Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src, std::string_view reduce,
                          bool include_self) {
  TORCH_CHECK(reduce == "sum", "WebGPU scatter_reduce supports only sum, got ",
              reduce);
  // The source may alias the elements that are cleared first.
  auto values = src.is_alias_of(self) ? duplicate(src) : src;
  if (!include_self) scatterValueInto(self, dim, index, 0);
  return scatterInto<true>(self, dim, index, values);
}
Tensor scatterReduceCopy(const Tensor& self, int64_t dim, const Tensor& index,
                         const Tensor& src, std::string_view reduce,
                         bool include_self) {
  auto out = duplicate(self);
  return scatterReduceInto(out, dim, index, src, reduce, include_self);
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("index.Tensor", TORCH_FN(indexGet));
  m.impl("_index_put_impl_", TORCH_FN(indexPut));
  m.impl("nonzero", TORCH_FN(nonzero));
  m.impl("index_select", TORCH_FN(indexSelect));
  m.impl("gather", TORCH_FN(gatherElements));
  m.impl("index_add", TORCH_FN(indexAddCopy));
  m.impl("index_add_", TORCH_FN(indexAddInto));
  m.impl("scatter.src", TORCH_FN(scatterCopy<false>));
  m.impl("scatter_.src", TORCH_FN(scatterInto<false>));
  m.impl("scatter.value", TORCH_FN(scatterValueCopy));
  m.impl("scatter_.value", TORCH_FN(scatterValueInto));
  m.impl("scatter_add", TORCH_FN(scatterCopy<true>));
  m.impl("scatter_add_", TORCH_FN(scatterInto<true>));
  m.impl("scatter_reduce.two", TORCH_FN(scatterReduceCopy));
  m.impl("scatter_reduce_.two", TORCH_FN(scatterReduceInto));
}
}  // namespace

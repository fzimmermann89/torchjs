#include <ATen/EmptyTensor.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/ops/full.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <emscripten.h>
#include <torch/library.h>

#include <bit>
namespace {
struct Hooks : at::PrivateUse1HooksInterface {
  bool isBuilt() const override { return true; }
  bool isAvailable() const override { return true; }
  bool hasPrimaryContext(c10::DeviceIndex i) const override { return i == 0; }
  c10::DeviceIndex deviceCount() const override { return 1; }
  c10::DeviceIndex getCurrentDevice() const override { return 0; }
  void setCurrentDevice(c10::DeviceIndex i) const override {
    TORCH_CHECK(i == 0, "Only WebGPU device 0 is available");
  }
  c10::DeviceIndex exchangeDevice(c10::DeviceIndex i) const override {
    setCurrentDevice(i);
    return 0;
  }
  c10::DeviceIndex maybeExchangeDevice(c10::DeviceIndex i) const override {
    if (i >= 0) setCurrentDevice(i);
    return 0;
  }
};
// Only strided metadata operations can use the CPU implementation here.
// TensorImpl retains its original device and StorageImpl.
void metadata(const c10::OperatorHandle& op, c10::Stack* stack) {
  // The Wasm storage-size calculation uses size_t, while offsets arrive as
  // int64.
  if (op.operator_name().name == "aten::as_strided" && !(*stack)[3].isNone()) {
    const auto offset = (*stack)[3].toInt();
    TORCH_CHECK(
        offset >= 0 &&
            offset <= UINT32_MAX / (*stack)[0].toTensor().element_size(),
        "Storage size calculation overflowed");
  }
  op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::CPU), stack);
}
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  static Hooks hooks;
  if (!at::isPrivateUse1HooksRegistered())
    at::RegisterPrivateUse1HooksInterface(&hooks);
  for (const char* name : {"view", "_reshape_alias", "as_strided", "unfold",
                           "view_as_real", "view_as_complex"})
    m.impl(name, torch::CppFunction::makeFromBoxedFunction<&metadata>());
}

struct Guard final
    : c10::impl::NoOpDeviceGuardImpl<c10::DeviceType::PrivateUse1> {
  c10::Device getDevice() const override {
    return {c10::DeviceType::PrivateUse1, 0};
  }
  void setDevice(c10::Device d) const override {
    TORCH_CHECK(d.is_privateuseone() && d.index() <= 0,
                "Only WebGPU device 0 is available");
  }
  c10::Device exchangeDevice(c10::Device d) const override {
    setDevice(d);
    return getDevice();
  }
  c10::Stream getStream(c10::Device) const noexcept override {
    return c10::Stream(c10::Stream::DEFAULT, getDevice());
  }
  c10::Stream exchangeStream(c10::Stream stream) const noexcept override {
    return getStream(stream.device());
  }
};
C10_REGISTER_GUARD_IMPL(PrivateUse1, Guard);

// Only storage handles cross the boundary. Device memory is never addressed
// through the Wasm heap. The last storage alias returns the buffer to the pool.
// clang-format off
EM_JS(uint32_t, reserveBuffer,(uint32_t bytes),{
 return globalThis.torchGPU.allocate(bytes);
});
EM_JS(void, releaseBuffer,(uint32_t id),{
 globalThis.torchGPU.release(id);
});
EM_JS(void, uploadBuffer,(uint32_t id,uint32_t offset,const void* source,uint32_t bytes),{
 globalThis.torchGPU.upload(id,offset,HEAPU8.subarray(source>>>0,(source>>>0)+bytes));
});
EM_JS(void, copyStorage,(uint32_t dst,uint32_t src,uint32_t bytes),{
 globalThis.torchGPU.copyStorage(dst,src,bytes);
});
// clang-format on
void release(void* ptr) {
  auto* handle = static_cast<uint32_t*>(ptr);
  releaseBuffer(*handle);
  delete handle;
}
c10::DataPtr own(uint32_t id) {
  auto* handle = new uint32_t(id);
  return {handle, handle, &release, at::Device(at::kPrivateUse1, 0)};
}
struct Allocator final : c10::Allocator {
  // WGSL storage uses one u32 per boolean. PyTorch offsets stay in elements.
  explicit Allocator(size_t scale = 1) : scale(scale) {}
  size_t scale;
  c10::DataPtr allocate(size_t bytes) override {
    TORCH_CHECK(bytes <= UINT32_MAX / scale, "WebGPU storage size overflow");
    return own(reserveBuffer(bytes * scale));
  }
  void copy_data(void*, const void*, size_t) const override {
    TORCH_CHECK(false, "Use WebGPU tensor copies");
  }
};
Allocator pool, boolPool(4);
Allocator* allocator(at::ScalarType dtype) {
  return dtype == at::kBool ? &boolPool : &pool;
}

constexpr auto gpuKey = c10::DispatchKey::PrivateUse1;
using at::Tensor;
using Shape = std::vector<int64_t>;

Tensor allocate(at::IntArrayRef shape, at::ScalarType dtype,
                std::optional<at::MemoryFormat> format = {}) {
  return Tensor(at::detail::empty_generic(
      shape, allocator(dtype), c10::DispatchKeySet(gpuKey), dtype, format));
}
void factory(const c10::OperatorHandle& op, c10::Stack* s) {
  auto& a = *s;
  bool strided = op.operator_name().name == "aten::empty_strided";
  auto b = strided ? 2 : 1;
  auto dtype = a[b].isNone() ? c10::get_default_dtype_as_scalartype()
                             : a[b].toScalarType();
  TORCH_CHECK(dtype == at::kComplexFloat || dtype == at::kFloat ||
                  dtype == at::kInt || dtype == at::kLong ||
                  dtype == at::kBool || dtype == at::kByte ||
                  dtype == at::kChar || dtype == at::kShort ||
                  dtype == at::kHalf || dtype == at::kBFloat16 ||
                  dtype == at::kDouble || dtype == at::kComplexDouble,
              "Unsupported native WebGPU dtype ", dtype);
  TORCH_CHECK(a[b + 1].isNone() || a[b + 1].toLayout() == at::kStrided,
              "Expected strided layout");
  TORCH_CHECK(a[b + 2].isNone() || a[b + 2].toDevice().index() <= 0,
              "Expected device 0");
  TORCH_CHECK(a[b + 3].isNone() || !a[b + 3].toBool(),
              "Cannot pin WebGPU storage");
  auto shape = a[0].toIntVector();
  auto out = strided
                 ? Tensor(at::detail::empty_strided_generic(
                       shape, a[1].toIntVector(), allocator(dtype),
                       c10::DispatchKeySet(gpuKey), dtype))
                 : allocate(shape, dtype, a[5].toOptional<at::MemoryFormat>());
  a.clear();
  a.emplace_back(std::move(out));
}

int64_t buffer(const Tensor& t) {
  TORCH_CHECK(t.device().is_privateuseone() &&
                  t.storage().data_ptr().get_deleter() == &release,
              "Expected a WebGPU allocation");
  return *static_cast<const uint32_t*>(t.storage().data_ptr().get());
}
TORCH_LIBRARY(webgpu, m) {
  m.def("buffer_id(Tensor tensor) -> int");
  m.def("readback(Tensor tensor) -> Tensor");
}

// Python owns the JSPI suspension. Calling this hook below ATen's autograd
// layer keeps Tensor.cpu(), numpy(force=True) and CPU copy_ on the same path.
Tensor readback(const Tensor& x) {
  static const auto op =
      c10::Dispatcher::singleton().findSchemaOrThrow("webgpu::readback", "");
  c10::Stack args{x};
  op.callBoxed(&args);
  return args[0].toTensor();
}

void resizeTensor(const c10::OperatorHandle&, c10::Stack* stack) {
  auto& a = *stack;
  const auto x = a[0].toTensor();
  const auto shape = a[1].toIntVector();
  const auto format = a[2].toOptional<at::MemoryFormat>();
  TORCH_CHECK(
      !format || *format == at::MemoryFormat::Contiguous ||
          (*format == at::MemoryFormat::ChannelsLast && shape.size() == 4) ||
          (*format == at::MemoryFormat::ChannelsLast3d && shape.size() == 5),
      "Unsupported WebGPU resize memory format");
  if (x.sizes() != at::IntArrayRef(shape)) {
    uint64_t count = 1;
    for (auto n : shape) {
      TORCH_CHECK(n >= 0 && n <= INT32_MAX, "Invalid WebGPU resize extent");
      TORCH_CHECK(!n || count <= UINT32_MAX / n,
                  "Storage size calculation overflowed");
      count *= n;
    }
    auto storage = x.storage();
    const auto scale = x.scalar_type() == at::kBool ? 4 : 1;
    const auto bytes = (count + x.storage_offset()) * x.element_size();
    TORCH_CHECK(bytes <= UINT32_MAX / scale,
                "Storage size calculation overflowed");
    if (count && bytes > storage.nbytes()) {
      auto replacement = allocator(x.scalar_type())->allocate(bytes);
      if (storage.nbytes())
        copyStorage(*static_cast<uint32_t*>(replacement.get()), buffer(x),
                    storage.nbytes() * scale);
      storage.set_data_ptr(std::move(replacement));
      storage.set_nbytes(size_t(bytes));
    }
    x.unsafeGetTensorImpl()->set_sizes_contiguous(shape);
  }
  if (format) x.unsafeGetTensorImpl()->empty_tensor_restride(*format);
  a.resize(1);
}

TORCH_LIBRARY_IMPL(webgpu, PrivateUse1, m) {
  m.impl("buffer_id", TORCH_FN(buffer));
}
TORCH_LIBRARY_IMPL(_, AutogradPrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFallthrough());
}
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("resize_", torch::CppFunction::makeFromBoxedFunction<&resizeTensor>());
  for (auto name : {"empty.memory_format", "empty_strided"})
    m.impl(name, torch::CppFunction::makeFromBoxedFunction<&factory>());
}
// Layout descriptors are borrowed for one
// synchronous JS call. WebGPU commands never reference Wasm memory afterwards.
struct Layout {
  int32_t id, kind, offset, rank;
  int32_t sizes[16], strides[16];
  explicit Layout(const Tensor& x, bool raw = false) {
    TORCH_CHECK(x.device().is_privateuseone(), "Expected WebGPU operand, got ",
                x.device());
    TORCH_CHECK(x.numel() > 0 && x.dim() <= 12,
                "Expected nonempty WebGPU tensor of rank <= 12");
    TORCH_CHECK(raw || x.scalar_type() == at::kBool ||
                    x.scalar_type() == at::kLong ||
                    x.scalar_type() == at::kComplexFloat ||
                    x.scalar_type() == at::kFloat,
                "Unsupported WebGPU layout ", x.scalar_type());
    TORCH_CHECK(x.storage_offset() <= INT32_MAX,
                "WebGPU storage offset overflow");
    id = buffer(x);
    kind = (x.scalar_type() == at::kLong ? 16 : 0) |
           (x.scalar_type() == at::kBool ? 8 : 0) | x.is_complex() |
           (x.is_conj() << 1) | (x.is_neg() << 2);
    offset = x.storage_offset();
    rank = x.dim();
    for (int i = 0; i < rank; i++) {
      TORCH_CHECK(x.stride(i) <= INT32_MAX && x.size(i) <= INT32_MAX,
                  "WebGPU tensor layout overflow");
      sizes[i] = x.size(i);
      strides[i] = x.stride(i);
    }
  }
};
// clang-format off
EM_JS(int,dispatch,(const char* op,const Layout* x,const Layout* y,const Layout* dst,double scalar,double alpha,const int32_t* dims,int n),{
 try {
  return globalThis.torchGPU.dispatch(UTF8ToString(op),HEAP32,x,y,dst,scalar,alpha,Array.from(HEAP32.subarray(dims>>>2,(dims>>>2)+n)));

 }catch(e){console.error(String(e));return 0;}
});
// clang-format on
Shape broadcast(Shape a, Shape b) {
  if (a.size() < b.size()) a.swap(b);
  for (size_t i = 0; i < b.size(); i++) {
    auto& lhs = a[a.size() - 1 - i];
    auto rhs = b[b.size() - 1 - i];
    TORCH_CHECK(lhs == rhs || lhs == 1 || rhs == 1,
                "Cannot broadcast WebGPU operands");
    if (lhs == 1) lhs = rhs;
  }
  return a;
}
Tensor adopt(uint32_t id, at::IntArrayRef shape, at::ScalarType dtype) {
  auto bytes = at::detail::computeStorageNbytesContiguous(
      shape, c10::elementSize(dtype));
  auto ptr = own(id);
  c10::Storage storage(c10::Storage::use_byte_size_t(), bytes, std::move(ptr));
  auto out = at::detail::make_tensor<c10::TensorImpl>(
      std::move(storage), c10::DispatchKeySet(gpuKey),
      c10::scalarTypeToTypeMeta(dtype));
  out.unsafeGetTensorImpl()->set_sizes_contiguous(shape);
  return out;
}
void selectWhere(const c10::OperatorHandle& op, c10::Stack* s) {
  auto mask = (*s)[0].toTensor(), yes = (*s)[1].toTensor(),
       no = (*s)[2].toTensor();
  if (c10::isReducedFloatingType(yes.scalar_type()) &&
      yes.scalar_type() == no.scalar_type()) {
    (*s)[1] = yes.to(at::kFloat);
    (*s)[2] = no.to(at::kFloat);
    selectWhere(op, s);
    (*s)[0] = (*s)[0].toTensor().to(yes.scalar_type());
    return;
  }
  TORCH_CHECK(mask.scalar_type() == at::kBool &&
                  yes.scalar_type() == no.scalar_type() &&
                  (yes.scalar_type() == at::kFloat ||
                   yes.scalar_type() == at::kComplexFloat),
              "Expected bool mask and matching float or complex data");
  auto shape = broadcast(mask.sizes().vec(),
                         broadcast(yes.sizes().vec(), no.sizes().vec()));
  if (!mask.numel() || !yes.numel() || !no.numel()) {
    s->clear();
    s->emplace_back(allocate(shape, yes.scalar_type()));
    return;
  }
  Layout a(mask), b(yes), c(no);
  int id = dispatch("where", &a, &b, &c, 0, 1, nullptr, 0);
  TORCH_CHECK(id, "WebGPU where failed");
  s->clear();
  s->emplace_back(adopt(id, shape, yes.scalar_type()));
}

bool storageOnly(at::ScalarType dtype) {
  return dtype != at::kFloat && dtype != at::kComplexFloat &&
         dtype != at::kBool && dtype != at::kLong;
}

#include "casts.cpp"

void copyValues(const Tensor& dst, const Tensor& src) {
  if (!dst.numel()) return;
  if (dst.scalar_type() != src.scalar_type() || dst.is_neg() || dst.is_conj() ||
      (storageOnly(src.scalar_type()) && (src.is_neg() || src.is_conj())))
    return castInto(dst, src);
  const bool raw = storageOnly(dst.scalar_type());
  Layout in(src, raw), out(dst, raw);
  TORCH_CHECK(dispatch(raw ? "copyBits" : "clone", &in, nullptr, &out,
                       src.element_size(), 1, nullptr, 0),
              "WebGPU copy failed");
}

// Reverse strides in the copy descriptor only. TensorImpl requires positive
// strides.
Tensor flip(const Tensor& x, at::IntArrayRef axes) {
  auto rank = std::max<int64_t>(1, x.dim());
  std::vector<bool> used(rank, false);
  for (auto d : axes) {
    d = c10::maybe_wrap_dim(d, x.dim());
    TORCH_CHECK(!used[d], "dim ", d,
                " appears multiple times in the list of dims");
    used[d] = true;
  }
  auto result = allocate(x.sizes(), x.scalar_type(), x.suggest_memory_format());
  if (x.numel()) {
    auto src = x.resolve_conj().resolve_neg();
    Layout from(src, true), to(result, true);
    for (int i = 0; i < from.rank; ++i)
      if (used[i]) {
        from.offset += (from.sizes[i] - 1) * from.strides[i];
        from.strides[i] *= -1;
      }
    TORCH_CHECK(dispatch("copyBits", &from, nullptr, &to,
                         x.scalar_type() == at::kBool ? 4 : x.element_size(), 1,
                         nullptr, 0),
                "WebGPU flip failed");
  }
  return result;
}

void copyInto(const c10::OperatorHandle&, c10::Stack* s) {
  auto dst = (*s)[0].toTensor(), src = (*s)[1].toTensor();
  if (dst.device().is_cpu() && src.device().is_privateuseone()) {
    dst.copy_(readback(src));
    s->resize(1);
    return;
  }
  TORCH_CHECK(
      dst.device().is_privateuseone() &&
          dst.sizes().vec() == broadcast(src.sizes().vec(), dst.sizes().vec()),
      "Invalid WebGPU copy");
  at::assert_no_internal_overlap(dst);
  if (src.device().is_cpu()) src = src.to(dst.device());
  if (!dst.is_same(src)) {
    if (dst.is_alias_of(src)) src = src.clone();
    copyValues(dst, src);
  }
  s->resize(1);
}

// Accumulate half and bfloat16 convolutions in float32 on the same GPU.
bool promoteConvolution(const c10::OperatorHandle& op, c10::Stack* s) {
  auto& a = *s;
  const auto dtype = a[0].toTensor().scalar_type();
  if (!c10::isReducedFloatingType(dtype)) return false;
  for (int i = 0; i < 3; i++)
    if (!a[i].isNone() && a[i].toTensor().defined()) {
      TORCH_CHECK(a[i].toTensor().scalar_type() == dtype,
                  "Expected equal convolution dtypes");
      a[i] = a[i].toTensor().to(at::kFloat);
    }
  op.redispatchBoxed(c10::DispatchKeySet(gpuKey), s);
  for (auto& value : a)
    if (value.toTensor().defined()) value = value.toTensor().to(dtype);
  return true;
}

// ATen routes ordinary convolution on external devices through this hook.
// Spatial vectors follow the same order as the dimensions after N and C.
void convolution(const c10::OperatorHandle& op, c10::Stack* stack) {
  if (promoteConvolution(op, stack)) return;
  auto& a = *stack;
  auto x = a[0].toTensor(), weight = a[1].toTensor();
  auto stride = a[3].toIntVector(), padding = a[4].toIntVector(),
       dilation = a[5].toIntVector();
  const auto rank = x.dim() - 2;
  const auto groups = a[8].toInt();
  const bool depthwise = groups > 1 && rank >= 1 && weight.dim() == x.dim() &&
                         groups == x.size(1) && groups == weight.size(0) &&
                         weight.size(1) == 1 && x.scalar_type() == at::kFloat &&
                         weight.scalar_type() == at::kFloat;
  TORCH_CHECK(rank >= 1 && rank <= 3 && weight.dim() == x.dim() &&
                  stride.size() == rank && padding.size() == rank &&
                  dilation.size() == rank &&
                  (depthwise || x.size(1) == weight.size(1)) &&
                  x.scalar_type() == weight.scalar_type() &&
                  (x.scalar_type() == at::kFloat || x.is_complex()) &&
                  !a[6].toBool() && (depthwise || groups == 1),
              "Expected depthwise or ungrouped WebGPU convolution in one to "
              "three dimensions");
  Shape shape = x.sizes().vec();
  shape[1] = weight.size(0);
  std::vector<int32_t> params;
  for (int i = 0; i < rank; ++i) {
    TORCH_CHECK(stride[i] > 0 && stride[i] <= INT32_MAX && padding[i] >= 0 &&
                    padding[i] <= INT32_MAX && dilation[i] > 0 &&
                    dilation[i] <= INT32_MAX,
                "Invalid convolution parameters");
    const auto span = x.size(i + 2) + 2 * padding[i] -
                      dilation[i] * (weight.size(i + 2) - 1) - 1;
    TORCH_CHECK(span >= 0, "Convolution kernel exceeds padded input");
    shape[i + 2] = span / stride[i] + 1;
    params.insert(params.end(), {int32_t(stride[i]), int32_t(padding[i]),
                                 int32_t(dilation[i])});
  }
  Layout input(x), kernel(weight);
  auto id = dispatch("convolution", &input, &kernel, nullptr, depthwise, 1,
                     params.data(), params.size());
  TORCH_CHECK(id, "WebGPU convolution failed");
  auto result = adopt(id, shape, x.scalar_type());
  if (!a[2].isNone() && a[2].toTensor().defined()) {
    auto bias = a[2].toTensor();
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == shape[1] &&
                    bias.device() == x.device() &&
                    bias.scalar_type() == x.scalar_type(),
                "Invalid convolution bias");
    Shape broadcast_shape(x.dim(), 1);
    broadcast_shape[1] = shape[1];
    result.add_(bias.view(broadcast_shape));
  }
  a.clear();
  a.emplace_back(std::move(result));
}

// ATen autograd supplies the requested derivatives in input, weight, bias
// order.
void convolutionBackward(const c10::OperatorHandle& op, c10::Stack* stack) {
  if (promoteConvolution(op, stack)) return;
  auto& a = *stack;
  auto grad = a[0].toTensor(), x = a[1].toTensor(), weight = a[2].toTensor();
  auto stride = a[3].toIntVector(), padding = a[4].toIntVector(),
       dilation = a[5].toIntVector();
  auto mask = a[9].toBoolList();
  const auto rank = x.dim() - 2;
  const auto groups = a[8].toInt();
  const bool depthwise = groups > 1 && rank >= 1 && weight.dim() == x.dim() &&
                         groups == x.size(1) && groups == weight.size(0) &&
                         weight.size(1) == 1 && x.scalar_type() == at::kFloat &&
                         weight.scalar_type() == at::kFloat;
  TORCH_CHECK(rank >= 1 && rank <= 3 && !a[6].toBool() &&
                  (depthwise || groups == 1) && stride.size() == rank &&
                  padding.size() == rank && dilation.size() == rank,
              "Expected ungrouped WebGPU convolution backward");
  std::vector<int32_t> params;
  Shape axes{0};
  for (int i = 0; i < rank; ++i) {
    params.insert(params.end(), {int32_t(stride[i]), int32_t(padding[i]),
                                 int32_t(dilation[i])});
    axes.push_back(i + 2);
  }
  auto derivative = [&](const char* op, const at::Tensor& left,
                        const at::Tensor& right, const at::Tensor& target) {
    Layout l(left), r(right);
    params.resize(3 * rank);
    for (int i = 0; i < rank; ++i) params.push_back(target.size(i + 2));
    auto id = dispatch(op, &l, &r, nullptr, depthwise, 1, params.data(),
                       params.size());
    TORCH_CHECK(id, "WebGPU convolution backward failed");
    return adopt(id, target.sizes().vec(), target.scalar_type());
  };
  a.clear();
  a.emplace_back(mask.get(0) ? derivative("convInputGrad", grad, weight, x)
                             : at::Tensor());
  a.emplace_back(mask.get(1) ? derivative("convWeightGrad", x, grad, weight)
                             : at::Tensor());
  a.emplace_back(mask.get(2) ? grad.sum(axes) : at::Tensor());
}

// Spatial interpolation and padding share their forward and adjoint geometry.
void spatial(const c10::OperatorHandle& op, c10::Stack* stack) {
  auto& a = *stack;
  const auto name = op.operator_name().name.substr(6);
  const bool backward = name.ends_with("_backward");
  const bool pad = name.starts_with("replication_pad");
  const bool linear = name.find("linear") != std::string::npos;
  const auto x = a[0].toTensor();
  const auto rank = name.at(name.find_last_of("123")) - '0';
  TORCH_CHECK(rank >= 1 && rank <= 3 &&
                  (x.dim() == rank + 2 || (pad && x.dim() == rank + 1)) &&
                  x.scalar_type() == at::kFloat,
              "Expected a float32 spatial tensor");
  auto shape = x.sizes().vec();
  auto sizes = a[pad && backward ? 2 : 1].toIntVector();
  bool align = false;
  if (pad) {
    TORCH_CHECK(sizes.size() == 2 * rank, "Invalid padding");
    for (auto width : sizes)
      TORCH_CHECK(width >= INT32_MIN && width <= INT32_MAX,
                  "Padding exceeds WebGPU limits");
    for (int d = 0; d < rank; ++d) {
      auto& n = shape[shape.size() - 1 - d];
      n += (backward ? -1 : 1) * (sizes[2 * d] + sizes[2 * d + 1]);
      TORCH_CHECK(n > 0 && n <= INT32_MAX, "Invalid padded extent");
    }
    if (backward)
      TORCH_CHECK(a[1].toTensor().sizes().vec() == shape,
                  "Invalid padding gradient");
  } else {
    size_t cursor = backward ? 3 : 2;
    if (linear) align = a[cursor++].toBool();
    TORCH_CHECK(sizes.size() == rank, "Invalid output size");
    if (backward) {
      auto original = a[2].toIntVector();
      TORCH_CHECK(original.size() == shape.size(), "Invalid input size");
      for (int i = 0; i < rank; ++i)
        TORCH_CHECK(sizes[i] == shape[i + 2], "Mismatched spatial gradient");
      sizes.assign(original.begin() + 2, original.end());
    }
    for (int i = 0; i < rank; ++i) {
      TORCH_CHECK(sizes[i] > 0 && sizes[i] <= INT32_MAX,
                  "Invalid resize extent");
      auto scale = a[cursor + i];
      TORCH_CHECK(
          scale.isNone() || align ||
              scale.toDouble() == (backward ? double(shape[i + 2]) / sizes[i]
                                            : double(sizes[i]) / shape[i + 2]),
          "Use explicit output size for fractional scales");
      shape[i + 2] = sizes[i];
    }
  }
  std::vector<int32_t> params(sizes.begin(), sizes.end());
  Layout input(x);
  int id = dispatch(pad      ? "replicate"
                    : linear ? "linearResize"
                             : "nearestResize",
                    &input, nullptr, nullptr, backward, align, params.data(),
                    params.size());
  TORCH_CHECK(id, "WebGPU spatial operation failed");
  a.clear();
  a.emplace_back(adopt(id, shape, x.scalar_type()));
}

// UntypedStorage.clone() exposes a storage as a byte tensor before copying it.
// Never let the Wasm CPU allocator interpret a WebGPU handle as host memory.
void setStorage(const c10::OperatorHandle&, c10::Stack* s) {
  auto& a = *s;
  auto x = a[0].toTensor();
  auto storage = a[1].toStorage();
  TORCH_CHECK(storage.device() == x.device() &&
                  storage.data_ptr().get_deleter() == &release,
              "Expected WebGPU storage");
  const auto offset = a.size() == 2 ? 0 : a[2].toInt();
  Shape shape = a.size() == 2
                    ? Shape{int64_t(storage.nbytes() / x.element_size())}
                    : a[3].toIntVector();
  Shape strides = a.size() == 2 ? Shape{} : a[4].toIntVector();
  TORCH_CHECK(offset >= 0 && offset <= INT32_MAX &&
                  (strides.empty() || strides.size() == shape.size()),
              "Invalid storage view");
  for (auto n : shape) TORCH_CHECK(n >= 0 && n <= INT32_MAX, "Invalid size");
  for (auto n : strides)
    TORCH_CHECK(n >= 0 && n <= INT32_MAX, "Invalid stride");
  auto bytes = strides.empty() ? at::detail::computeStorageNbytesContiguous(
                                     shape, x.element_size(), offset)
                               : at::detail::computeStorageNbytes(
                                     shape, strides, x.element_size(), offset);
  TORCH_CHECK(bytes <= storage.nbytes(), "WebGPU storage is too small");
  TORCH_CHECK(x.scalar_type() != at::kBool && storage.allocator() != &boolPool,
              "Boolean tensors require word-addressed storage");
  auto impl = x.unsafeGetTensorImpl();
  impl->set_storage_keep_dtype(std::move(storage));
  impl->set_storage_offset(offset);
  if (strides.empty())
    impl->set_sizes_contiguous(shape);
  else
    impl->set_sizes_and_strides(shape, strides);
  a.resize(1);
}

void pool2d(const c10::OperatorHandle& op, c10::Stack* s) {
  auto& a = *s;
  const bool backward = a.size() == 8;
  const auto x = a[0].toTensor();
  auto input = a[backward ? 1 : 0].toTensor();
  TORCH_CHECK(x.scalar_type() == at::kFloat &&
                  input.scalar_type() == at::kFloat &&
                  (input.dim() == 3 || input.dim() == 4),
              "Expected CHW or NCHW float input");
  // Use ATen's shape checks and ceil-mode rules for both passes.
  c10::Stack shapeArgs;
  for (int i = 0; i < 6; ++i) shapeArgs.push_back(a[i + backward]);
  shapeArgs[0] = Tensor(at::detail::empty_strided_meta(
      input.sizes(), input.strides(), input.scalar_type()));
  static const auto forward = c10::Dispatcher::singleton().findSchemaOrThrow(
      "aten::max_pool2d_with_indices", "");
  forward.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::Meta),
                          &shapeArgs);
  auto shape = shapeArgs[0].toTensor().sizes().vec();
  auto indices = backward ? a[7].toTensor() : allocate(shape, at::kLong);
  TORCH_CHECK(indices.scalar_type() == at::kLong &&
                  indices.sizes().vec() == shape &&
                  (!backward || x.sizes().vec() == shape),
              "Invalid pooling gradient or indices");
  auto out = allocate(backward ? input.sizes().vec() : shape, at::kFloat);
  std::vector<int32_t> params;
  for (int i = 1; i <= 4; ++i) {
    auto v = a[i + backward].toIntVector();
    if (i == 2 && v.empty()) v = a[1 + backward].toIntVector();
    TORCH_CHECK(v.size() == 1 || v.size() == 2, "Invalid pooling geometry");
    params.push_back(v.front());
    params.push_back(v.back());
  }
  if (out.numel()) {
    Layout src(x), dst(out), idx(indices);
    TORCH_CHECK(dispatch("maxPool", &src, &idx, &dst, backward, 1,
                         params.data(), params.size()),
                "WebGPU pooling failed");
  }
  a.clear();
  a.emplace_back(out);
  if (!backward) a.emplace_back(indices);
}

#include "empty.cpp"
void compute(const c10::OperatorHandle& op, c10::Stack* s) {
  if (handleEmpty(op, s)) return;

  auto& a = *s;
  auto name = op.operator_name().name.substr(6);
  if (a[0].toTensor().device().is_cpu() && (name == "add" || name == "mul") &&
      a[1].isTensor() && a[0].toTensor().dim() == 0 &&
      (name == "mul" || a[2].toScalar().toDouble() == 1))
    std::swap(a[0], a[1]);
  const bool comparison = name == "le" || name == "lt" || name == "ge" ||
                          name == "gt" || name == "eq" || name == "ne";
  // Longs use packed words. Convert them before mixed floating point kernels.
  if (comparison || name == "add" || name == "sub" || name == "mul" ||
      name == "div") {
    auto lhs = a[0].toTensor().scalar_type();
    if (a[1].isTensor()) {
      auto rhs = a[1].toTensor().scalar_type();
      if (lhs == at::kLong && (rhs == at::kFloat || rhs == at::kComplexFloat))
        a[0] = a[0].toTensor().to(at::kFloat);
      if (rhs == at::kLong && (lhs == at::kFloat || lhs == at::kComplexFloat))
        a[1] = a[1].toTensor().to(at::kFloat);
    } else if (lhs == at::kLong && a[1].isDouble()) {
      a[0] = a[0].toTensor().to(at::kFloat);
    }
  }
  if (a.size() > 1 && a[1].isTensor() &&
      a[0].toTensor().scalar_type() == at::kFloat &&
      c10::isReducedFloatingType(a[1].toTensor().scalar_type()) &&
      (name == "add" || name == "add_" || name == "sub" || name == "sub_" ||
       name == "mul" || name == "mul_" || name == "div" || name == "div_"))
    a[1] = a[1].toTensor().to(at::kFloat);
  if (name == "all" || name == "any") {
    const auto type = a[0].toTensor().scalar_type();
    if (storageOnly(type) || type == at::kLong) {
      // Evaluate truth before narrowing. A nonzero double may underflow in f32.
      a[0] = a[0].toTensor().to(at::kBool);
      compute(op, s);
      if (type == at::kByte) a[0] = a[0].toTensor().to(at::kByte);
      return;
    }
  }
  if (name == "sum" &&
      at::isIntegralType(a[0].toTensor().scalar_type(), true) &&
      (a.back().isNone() || a.back().toScalarType() == at::kLong))
    a[0] = a[0].toTensor().to(at::kLong);
  const auto& x = a[0].toTensor();
  if (name == "isclose" && x.scalar_type() != at::kFloat) {
    auto y = a[1].toTensor();
    TORCH_CHECK(y.scalar_type() == x.scalar_type(),
                "Expected matching isclose dtypes");
    const auto rtol = a[2].toDouble(), atol = a[3].toDouble();
    TORCH_CHECK(rtol >= 0 && atol >= 0, "Expected nonnegative tolerances");
    if (y.device().is_cpu() && y.dim() == 0) y = y.to(x.device());
    auto shape = broadcast(x.sizes().vec(), y.sizes().vec());
    Layout lhs(x, true), rhs(y, true);
    int32_t params[] = {castKind(x.scalar_type()),
                        a[4].toBool(),
                        x.is_neg(),
                        y.is_neg(),
                        x.is_conj(),
                        y.is_conj()};
    auto id =
        dispatch("compareStorage", &lhs, &rhs, nullptr, rtol, atol, params, 6);
    TORCH_CHECK(id, "WebGPU isclose failed");
    a.clear();
    a.emplace_back(adopt(id, shape, at::kBool));
    return;
  }
  if (name == "clone" &&
      (storageOnly(x.scalar_type()) || !x.numel() ||
       (!a[1].isNone() &&
        a[1].toMemoryFormat() != at::MemoryFormat::Contiguous))) {
    auto format = a[1].toOptional<at::MemoryFormat>().value_or(
        at::MemoryFormat::Preserve);
    auto out = allocate(x.sizes(), x.scalar_type(),
                        format == at::MemoryFormat::Preserve
                            ? at::MemoryFormat::Contiguous
                            : format);
    if (format == at::MemoryFormat::Preserve &&
        x.is_non_overlapping_and_dense())
      out.as_strided_(x.sizes(), x.strides());
    copyValues(out, x);
    a.clear();
    a.emplace_back(std::move(out));
    return;
  }
  if ((name == "zero_" || name == "fill_") &&
      (storageOnly(x.scalar_type()) || x.scalar_type() == at::kLong ||
       !x.numel())) {
    if (x.numel()) {
      auto value = name == "zero_" ? at::Scalar(0) : a[1].toScalar();
      auto scalar = at::full({}, value, at::TensorOptions(x.scalar_type()))
                        .to(x.device());
      copyValues(x, scalar);
    }
    a.resize(1);
    return;
  }
  // WGSL arithmetic uses float32. Round once when the ATen result is
  // written to reduced-precision storage, including in-place updates.
  if (c10::isReducedFloatingType(x.scalar_type())) {
    const auto original = x;
    bool mixed = false;
    for (auto& value : a) {
      if (!value.isTensor()) continue;
      auto t = value.toTensor();
      if (c10::isReducedFloatingType(t.scalar_type()))
        value = t.to(at::kFloat);
      else if (t.dim() && t.scalar_type() == at::kFloat)
        mixed = true;
    }
    compute(op, s);
    auto result = a[0].toTensor();
    if (op.schema().is_mutable()) {
      original.copy_(result);
      a[0] = original;
    } else if (!mixed && result.scalar_type() == at::kFloat) {
      a[0] = result.to(original.scalar_type());
    }
    return;
  }
  Layout input(x);
  std::optional<Layout> other;
  auto dtype = x.scalar_type();
  Shape shape = x.sizes().vec();
  if (name == "mul" && dtype == at::kBool && a[1].isTensor() &&
      a[1].toTensor().scalar_type() == at::kBool)
    name = "bitwise_and";
  const bool logical = name == "bitwise_and" || name == "bitwise_or";
  if (logical)
    TORCH_CHECK(
        dtype == at::kBool && a[1].toTensor().scalar_type() == at::kBool,
        "Expected boolean operands");
  if (dtype == at::kBool)
    TORCH_CHECK(logical || name == "bitwise_not" || name == "all" ||
                    name == "any" || name == "clone" || name == "fill_" ||
                    name == "zero_",
                "Unsupported boolean operation ", name);
  if (dtype == at::kLong)
    TORCH_CHECK(comparison || name == "add" || name == "sub" || name == "mul" ||
                    name == "add_" || name == "sub_" || name == "mul_" ||
                    name == "remainder" || name == "clone" || name == "amax" ||
                    name == "amin" || name == "sum" || name == "clamp" ||
                    name == "zero_",
                "Unsupported integer operation ", name);
  std::vector<int32_t> dims;
  double scalar = 0, alpha = 1;
  if (name == "argmax" || name == "argmin") {
    TORCH_CHECK(dtype == at::kFloat && !a[1].isNone(),
                "Expected float32 input and an axis");
    auto axis = a[1].toInt();
    if (axis < 0) axis += x.dim();
    TORCH_CHECK(axis >= 0 && axis < x.dim() && x.size(axis) <= 16777216,
                "Invalid arg reduction axis");
    scalar = axis;
    alpha = a[2].toBool();
    if (alpha)
      shape[axis] = 1;
    else
      shape.erase(shape.begin() + axis);
    dtype = at::kLong;
  } else if (name == "all" || name == "any" || name == "isfinite" ||
             name == "isnan") {
    if (a.size() == 3) {
      auto axis = a[1].toInt();
      if (axis < 0) axis += x.dim();
      TORCH_CHECK(axis >= 0 && axis < x.dim(),
                  "Invalid boolean reduction axis");
      dims.push_back(axis);
      alpha = a[2].toBool();
      if (alpha)
        shape[axis] = 1;
      else
        shape.erase(shape.begin() + axis);
    } else if (name == "all" || name == "any")
      shape.clear();
    dtype = at::kBool;
  } else if (name == "round" && a.size() == 2) {
    TORCH_CHECK(dtype == at::kFloat && std::abs(a[1].toInt()) <= 37,
                "Unsupported decimal rounding");
    scalar = a[1].toInt();
    name = "roundDecimals";
  } else if (name == "linalg_vector_norm") {
    TORCH_CHECK(a[1].toScalar().toDouble() == 2 &&
                    (a[4].isNone() || a[4].toScalarType() == dtype),
                "Expected Euclidean norm without dtype conversion");
    shape.clear();
    auto axes = a[2].isNone() ? Shape{} : a[2].toIntVector();
    alpha = a[3].toBool();
    std::vector<bool> used(x.dim(), axes.empty());
    for (auto axis : axes) {
      if (axis < 0) axis += x.dim();
      TORCH_CHECK(axis >= 0 && axis < x.dim() && !used[axis],
                  "Invalid norm dimension");
      used[axis] = true;
      dims.push_back(axis);
    }
    for (int64_t i = 0; i < x.dim(); ++i)
      if (!used[i] || alpha) shape.push_back(used[i] ? 1 : x.size(i));
    dtype = at::kFloat;
  } else if (name == "isclose") {
    const auto& y = a[1].toTensor();
    TORCH_CHECK(dtype == at::kFloat && y.scalar_type() == dtype,
                "Expected float32 isclose operands");
    scalar = a[2].toDouble();
    alpha = a[3].toDouble();
    TORCH_CHECK(scalar >= 0 && alpha >= 0, "Expected nonnegative tolerances");
    dims.push_back(a[4].toBool());
    if (y.device().is_cpu() && y.dim() == 0) {
      auto value = y.item().toFloat();
      dims.push_back(std::bit_cast<int32_t>(value));
    } else
      other.emplace(y);
    shape = broadcast(shape, y.sizes().vec());
    dtype = at::kBool;
  } else if (name == "clamp" && dtype == at::kLong) {
    TORCH_CHECK(!a[1].isNone() || !a[2].isNone(),
                "clamp requires at least one bound");
    for (int i : {1, 2}) {
      TORCH_CHECK(a[i].isNone() || a[i].toScalar().isIntegral(false),
                  "Expected integer clamp bounds");
      uint64_t bound = a[i].isNone() ? (i == 1 ? INT64_MIN : INT64_MAX)
                                     : a[i].toScalar().toLong();
      dims.push_back(int32_t(bound));
      dims.push_back(int32_t(bound >> 32));
    }
  } else if (name == "clamp") {
    TORCH_CHECK(dtype == at::kFloat && !(a[1].isNone() && a[2].isNone()),
                "Expected float32 clamp with a bound");
    scalar = a[1].isNone() ? -INFINITY : a[1].toScalar().toDouble();
    alpha = a[2].isNone() ? INFINITY : a[2].toScalar().toDouble();
  } else if (name == "mm" || name == "bmm") {
    const auto& y = a[1].toTensor();
    const int rank = name == "mm" ? 2 : 3;
    TORCH_CHECK(x.dim() == rank && y.dim() == rank &&
                    y.scalar_type() == dtype && x.size(-1) == y.size(-2) &&
                    (rank == 2 || x.size(0) == y.size(0)),
                "Incompatible WebGPU matrix operands");
    other.emplace(y);
    shape.back() = y.size(-1);
  } else if (name == "abs" || name == "angle") {
    dtype = at::kFloat;
  } else if (name == "_fft_c2c" || name == "_fft_c2r" || name == "sum" ||
             name == "mean" || name == "amax" || name == "amin") {
    const bool global = a.size() == 2;
    const bool extrema = name == "amax" || name == "amin";
    TORCH_CHECK(!extrema || !x.is_complex(), "Expected a real tensor");
    auto axes = global || a[1].isNone() ? Shape{} : a[1].toIntVector();
    std::vector<bool> used(shape.size());
    for (auto axis : axes) {
      if (axis < 0) axis += x.dim();
      TORCH_CHECK(axis >= 0 && axis < x.dim() && !used[axis],
                  "Invalid or duplicate axis");
      used[axis] = true;
      dims.push_back(axis);
    }
    if (name == "_fft_c2c" || name == "_fft_c2r") {
      TORCH_CHECK(x.is_complex() && !dims.empty(),
                  "Expected complex input and FFT dimensions");
      scalar = a[2].toInt();
      if (name == "_fft_c2r") {
        alpha = a[3].toInt();
        shape[dims.back()] = a[3].toInt();
        dtype = at::kFloat;
      } else {
        alpha = a[3].toBool();
        if (a.size() == 5) {
          auto dst = a[4].toTensor();
          TORCH_CHECK(dst.sizes() == x.sizes() && dst.scalar_type() == dtype &&
                          !dst.is_conj() && !dst.is_neg(),
                      "Incompatible FFT output");
          Layout out(dst);
          TORCH_CHECK(dispatch(name.c_str(), &input, nullptr, &out, scalar,
                               alpha, dims.data(), dims.size()),
                      "WebGPU FFT failed");
          a.clear();
          a.emplace_back(std::move(dst));
          return;
        }
      }
    } else {
      if (!extrema) {
        const auto& cast = a[global ? 1 : 3];
        TORCH_CHECK(cast.isNone() || cast.toScalarType() == dtype,
                    "Unsupported reduction cast");
      }
      alpha = !global && a[2].toBool();
      for (int i = x.dim() - 1; i >= 0; i--)
        if (used[i] || dims.empty()) {
          if (alpha)
            shape[i] = 1;
          else
            shape.erase(shape.begin() + i);
        }
    }
  } else if (name == "roll") {
    auto shifts = a[1].toIntVector();
    auto axes = a[2].toIntVector();
    TORCH_CHECK(
        !shifts.empty() &&
            (axes.empty() ? shifts.size() == 1 : axes.size() == shifts.size()),
        "Invalid roll dimensions");
    if (axes.empty()) {
      if (x.numel()) dims.push_back(shifts[0] % x.numel());
    } else {
      for (size_t i = 0; i < axes.size(); ++i) {
        auto axis = axes[i];
        if (axis < 0) axis += x.dim();
        TORCH_CHECK(axis >= 0 && axis < x.dim(), "Invalid roll axis");
        dims.push_back(axis);
        dims.push_back(x.size(axis) ? shifts[i] % x.size(axis) : 0);
      }
    }
  } else if (name == "conv1d") {
    auto& w = a[1].toTensor();
    Shape one{1};
    TORCH_CHECK(x.dim() == 3 && w.dim() == 3 && x.size(1) == w.size(1) &&
                    x.scalar_type() == w.scalar_type() && a[2].isNone() &&
                    a[3].toIntVector() == one && a[4].toStringRef() == "same" &&
                    a[5].toIntVector() == one && a[6].toInt() == 1,
                "Expected equal dtype unit-stride same convolution");
    TORCH_CHECK(!x.requires_grad() && !w.requires_grad(),
                "Native conv1d supports inference only");
    shape[1] = w.size(0);
    other.emplace(w);
  } else if (name == "bitwise_not") {
    TORCH_CHECK(dtype == at::kBool, "Expected boolean input");
  } else if (name == "zero_") {
    name = "fill_";
  } else if (name == "clone") {
    TORCH_CHECK(a[1].isNone() ||
                    a[1].toMemoryFormat() == at::MemoryFormat::Contiguous ||
                    a[1].toMemoryFormat() == at::MemoryFormat::Preserve,
                "Unsupported clone memory format");
  } else if (a.size() > 1) {
    if (a[1].isTensor()) {
      const auto& y = a[1].toTensor();
      if (y.device().is_cpu() && y.dim() == 0 && y.is_complex()) {
        TORCH_CHECK(
            name == "mul" || name == "div" || name == "add" || name == "sub",
            "Unsupported complex scalar operation");
        auto z = y.item().toComplexDouble();
        scalar = z.real();
        alpha = z.imag();
        if (name == "add" || name == "sub")
          TORCH_CHECK(a[2].toScalar().toDouble() == 1, "Expected unit alpha");
        name = "complex_" + name;
        dtype = at::kComplexFloat;
      } else if (y.device().is_cpu() && y.dim() == 0 && !y.is_complex()) {
        scalar = y.item().toDouble();
        TORCH_CHECK(dtype != at::kLong ||
                        (c10::isIntegralType(y.scalar_type(), false) &&
                         std::abs(scalar) <= 9007199254740991.),
                    "Expected exact integer scalar");
      } else {
        TORCH_CHECK(
            y.scalar_type() == dtype ||
                (dtype != at::kLong && (y.scalar_type() == at::kFloat ||
                                        y.scalar_type() == at::kComplexFloat)),
            "Unsupported operand type");
        other.emplace(y);
        if (name == "vdot") {
          TORCH_CHECK(x.dim() == 1 && x.sizes() == y.sizes() &&
                          dtype == y.scalar_type(),
                      "Expected equal vectors");
          shape.clear();
        } else {
          shape = broadcast(shape, y.sizes().vec());
          if (y.is_complex()) dtype = at::kComplexFloat;
        }
      }
    } else
      scalar = a[1].toScalar().toDouble();
    if (name == "polar" || name == "complex") {
      TORCH_CHECK(dtype == at::kFloat && other, "Expected two float tensors");
      dtype = at::kComplexFloat;
    }
    if (name == "lerp") scalar = a[2].toScalar().toDouble();
    if (comparison) {
      TORCH_CHECK(dtype != at::kComplexFloat || name == "eq" || name == "ne",
                  "Cannot order complex numbers");
      dtype = at::kBool;
    }
    if (name == "add" || name == "sub" || name == "add_" || name == "sub_")
      alpha = a[2].toScalar().toDouble();
  }
  if (name == "add_" || name == "mul_" || name == "div_" || name == "sub_" ||
      name == "fill_") {
    TORCH_CHECK(!x.is_conj() && !x.is_neg() && shape == x.sizes().vec() &&
                    dtype == x.scalar_type(),
                "Invalid in-place destination");
    if (name != "fill_") at::assert_no_internal_overlap(x);
    TORCH_CHECK(dtype != at::kLong || alpha == 1,
                "Expected unit integer alpha");
    name.pop_back();
    TORCH_CHECK(dispatch(name.c_str(), &input, other ? &*other : nullptr,
                         &input, scalar, alpha, nullptr, 0),
                "WebGPU in-place operation failed");
    a.resize(1);
    return;
  }
  if (x.scalar_type() == at::kLong && name != "amax" && name != "amin" &&
      name != "sum") {
    if (name == "remainder")
      TORCH_CHECK(!other && scalar > 0 && scalar <= INT32_MAX,
                  "Expected positive i32 modulus");
    TORCH_CHECK(alpha == 1 && std::trunc(scalar) == scalar &&
                    std::abs(scalar) <= 9007199254740991.,
                "Expected exact integer operands with unit alpha");
  }
  int id = dispatch(name.c_str(), &input, other ? &*other : nullptr, nullptr,
                    scalar, alpha, dims.data(), dims.size());
  TORCH_CHECK(id, "WebGPU dispatch failed for ", name);
  Tensor result = adopt(id, shape, dtype);
  a.clear();
  a.emplace_back(std::move(result));
}
void transfer(const c10::OperatorHandle&, c10::Stack* s) {
  auto& a = *s;
  auto x = a[0].toTensor();
  const auto dtype = a[1].isNone() ? x.scalar_type() : a[1].toScalarType();
  TORCH_CHECK(a[2].isNone() || a[2].toLayout() == at::kStrided,
              "Expected strided layout");
  if (!a[3].isNone() && a[3].toDevice().is_cpu() &&
      x.device().is_privateuseone()) {
    TORCH_CHECK(a[4].isNone() || !a[4].toBool(), "Cannot pin Wasm storage");
    auto host = readback(x);
    auto format = a[6].toOptional<at::MemoryFormat>();
    if (format && *format != at::MemoryFormat::Preserve)
      host = host.contiguous(*format);
    a.clear();
    a.emplace_back(host.to(dtype));
    return;
  }
  TORCH_CHECK(a[3].isNone() || (a[3].toDevice().is_privateuseone() &&
                                a[3].toDevice().index() <= 0),
              "Use cpu() for WebGPU readback");
  TORCH_CHECK(a[4].isNone() || !a[4].toBool(), "Cannot pin WebGPU storage");
  auto format =
      a[6].toOptional<at::MemoryFormat>().value_or(at::MemoryFormat::Preserve);
  if (format != at::MemoryFormat::Preserve &&
      format != at::MemoryFormat::Contiguous) {
    auto out = allocate(x.sizes(), dtype, format);
    out.copy_(x);
    a.clear();
    a.emplace_back(out);
    return;
  }
  if (x.device().is_cpu()) {
    x = x.to(dtype).resolve_conj().contiguous();

    TORCH_CHECK(!x.is_quantized() && x.element_size() >= 1,
                "Unsupported transfer dtype ", dtype);
    auto out = allocate(x.sizes(), dtype);
    if (dtype == at::kBool) x = x.to(at::kInt);
    if (x.numel()) uploadBuffer(buffer(out), 0, x.const_data_ptr(), x.nbytes());

    a.clear();
    a.emplace_back(std::move(out));
  } else {
    if (x.scalar_type() != dtype) {
      auto out = allocate(x.sizes(), dtype);
      castInto(out, x);
      a.clear();
      a.emplace_back(std::move(out));
      return;
    }
    a.clear();
    a.emplace_back(x.clone());
  }
}
void join(const c10::OperatorHandle& op, c10::Stack* s) {
  auto tensors = s->at(0).toTensorVector();
  TORCH_CHECK(!tensors.empty(), "Cannot stack an empty list");
  const bool stack = op.operator_name().name == "aten::stack";
  auto axis = s->at(1).toInt();
  auto& first = tensors.front();
  auto shape = first.sizes().vec();
  const int64_t rank = first.dim() + stack;
  if (axis < 0) axis += rank;
  TORCH_CHECK(axis >= 0 && axis < rank, "Invalid join dimension");
  int64_t length = 0;
  for (const auto& t : tensors) {
    TORCH_CHECK(t.dim() == first.dim() &&
                    t.scalar_type() == first.scalar_type() &&
                    t.device() == first.device(),
                "Expected matching inputs");
    for (int64_t d = 0; d < t.dim(); ++d)
      if (stack || d != axis)
        TORCH_CHECK(t.size(d) == first.size(d), "Mismatched join dimension");
    length += stack ? 1 : t.size(axis);
  }
  if (stack)
    shape.insert(shape.begin() + axis, length);
  else
    shape[axis] = length;
  auto out = allocate(shape, first.scalar_type());
  int64_t pos = 0;
  for (const auto& t : tensors) {
    auto dst =
        stack ? out.select(axis, pos) : out.narrow(axis, pos, t.size(axis));
    pos += stack ? 1 : t.size(axis);
    if (!t.numel()) continue;
    copyValues(dst, t);
  }
  s->clear();
  s->emplace_back(std::move(out));
}
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  for (auto name : {"replication_pad1d", "replication_pad1d_backward",
                    "upsample_nearest1d", "upsample_nearest1d_backward",
                    "upsample_linear1d", "upsample_linear1d_backward",
                    "replication_pad2d", "replication_pad2d_backward",
                    "upsample_nearest2d", "upsample_nearest2d_backward",
                    "upsample_bilinear2d", "upsample_bilinear2d_backward",
                    "replication_pad3d", "replication_pad3d_backward",
                    "upsample_nearest3d", "upsample_nearest3d_backward",
                    "upsample_trilinear3d", "upsample_trilinear3d_backward"})
    m.impl(name, torch::CppFunction::makeFromBoxedFunction<&spatial>());
  c10::SetAllocator(at::kPrivateUse1, &pool);
  for (auto name :
       {"set_.source_Storage", "set_.source_Storage_storage_offset"})
    m.impl(name, torch::CppFunction::makeFromBoxedFunction<&setStorage>());
  for (auto name :
       {"max_pool2d_with_indices", "max_pool2d_with_indices_backward"})
    m.impl(name, torch::CppFunction::makeFromBoxedFunction<&pool2d>());
  m.impl("_to_copy", torch::CppFunction::makeFromBoxedFunction<&transfer>());
  for (auto name : {"stack", "cat"})
    m.impl(name, torch::CppFunction::makeFromBoxedFunction<&join>());
  m.impl("convolution_backward_overrideable",
         torch::CppFunction::makeFromBoxedFunction<&convolutionBackward>());
  m.impl("convolution_overrideable",
         torch::CppFunction::makeFromBoxedFunction<&convolution>());
  m.impl("where.self",
         torch::CppFunction::makeFromBoxedFunction<&selectWhere>());
  m.impl("flip", TORCH_FN(flip));
  m.impl("copy_", torch::CppFunction::makeFromBoxedFunction<&copyInto>());
  for (auto name : {"argmax",
                    "argmin",
                    "zero_",
                    "isclose",
                    "linalg_vector_norm",
                    "relu",
                    "clamp",
                    "pow.Tensor_Scalar",
                    "round.decimals",
                    "polar",
                    "complex",
                    "_fft_c2r",
                    "_fft_c2c.out",
                    "lerp.Scalar",
                    "fill_.Scalar",
                    "mul_.Tensor",
                    "div_.Tensor",
                    "sub_.Tensor",
                    "bitwise_and.Tensor",
                    "bitwise_or.Tensor",
                    "remainder.Scalar",
                    "isfinite",
                    "isnan",
                    "bitwise_not",
                    "all.dim",
                    "any.dim",
                    "all",
                    "any",
                    "mm",
                    "bmm",
                    "angle",
                    "abs",
                    "add_.Tensor",
                    "conv1d.padding",
                    "round",
                    "floor",
                    "ceil",
                    "sqrt",
                    "exp",
                    "log",
                    "sin",
                    "cos",
                    "reciprocal",
                    "sgn",
                    "le.Scalar",
                    "lt.Scalar",
                    "ge.Scalar",
                    "gt.Scalar",
                    "eq.Scalar",
                    "ne.Scalar",
                    "le.Tensor",
                    "lt.Tensor",
                    "ge.Tensor",
                    "gt.Tensor",
                    "eq.Tensor",
                    "ne.Tensor",
                    "roll",
                    "amax",
                    "amin",
                    "mean",
                    "mean.dim",
                    "sum",
                    "clone",
                    "mul.Tensor",
                    "div.Tensor",
                    "add.Tensor",
                    "sub.Tensor",
                    "neg",
                    "_conj_physical",
                    "vdot",
                    "sum.dim_IntList",
                    "_fft_c2c",
                    "maximum",
                    "clamp_min"})
    m.impl(name, torch::CppFunction::makeFromBoxedFunction<&compute>());
}
}  // namespace

#include "indexing.cpp"

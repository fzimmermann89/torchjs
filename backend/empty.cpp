// No WebGPU thread can read from a zero-sized input. Ask the same ATen
// operator's Meta kernel to validate shapes, strides and dtype promotion.
// Only reductions over an empty axis can produce values in this path.
bool handleEmpty(const c10::OperatorHandle& op, c10::Stack* s) {
  const auto& x = s->front().toTensor();
  if (x.numel() &&
      (s->size() < 2 || !(*s)[1].isTensor() || (*s)[1].toTensor().numel()))
    return false;
  const auto& name = op.operator_name().name;
  if (name == "aten::fill_" || name == "aten::zero_" || name == "aten::clone")
    return false;  // These already handle empty storage and memory format.

  c10::Stack meta(*s);
  for (auto& arg : meta) {
    if (!arg.isTensor()) continue;
    const auto& t = arg.toTensor();
    if (!t.defined() || (t.device().is_cpu() && t.dim() == 0)) continue;
    TORCH_CHECK(t.device().is_privateuseone(),
                "Expected a WebGPU tensor or a CPU scalar");
    Tensor placeholder(at::detail::empty_strided_meta(t.sizes(), t.strides(),
                                                      t.scalar_type()));
    arg = std::move(placeholder);
  }
  op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::Meta), &meta);
  const auto& spec = meta.at(0).toTensor();
  if (op.schema().is_mutable()) {
    // All mutable registrations here write to self except _fft_c2c.out.
    auto dst = name == "aten::_fft_c2c" ? s->back().toTensor() : x;
    TORCH_CHECK(!dst.numel() && dst.sizes() == spec.sizes(),
                "Invalid empty WebGPU destination");
    s->clear();
    s->emplace_back(std::move(dst));
    return true;
  }
  Tensor out(at::detail::empty_strided_generic(
      spec.sizes(), spec.strides(), allocator(spec.scalar_type()),
      c10::DispatchKeySet(gpuKey), spec.scalar_type()));
  if (out.numel()) {
    if (name == "aten::all")
      out.fill_(true);
    else if (name == "aten::mean") {
      if (out.is_complex())
        out.view({out.numel()})
            .view(c10::toRealValueType(out.scalar_type()))
            .fill_(NAN);
      else
        out.fill_(NAN);
    } else if (name == "aten::sum" || name == "aten::any" ||
               name == "aten::mm" || name == "aten::bmm" ||
               name == "aten::vdot")
      out.zero_();
    else if (name == "aten::linalg_vector_norm" &&
             (*s)[1].toScalar().toDouble() == 2)
      out.zero_();
    else
      TORCH_CHECK(false, "No WebGPU empty reduction identity for ", name);
  }
  s->clear();
  s->emplace_back(std::move(out));
  return true;
}

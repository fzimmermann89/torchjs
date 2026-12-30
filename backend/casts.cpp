// Included by aten.cpp. Pass scalar kinds explicitly because the JS storage
// descriptor alone cannot distinguish e.g. half, bfloat16 and int16.
int castKind(at::ScalarType dtype) {
  switch (dtype) {
    case at::kBool:
      return 0;
    case at::kByte:
      return 1;
    case at::kChar:
      return 2;
    case at::kShort:
      return 3;
    case at::kInt:
      return 4;
    case at::kLong:
      return 5;
    case at::kHalf:
      return 6;
    case at::kBFloat16:
      return 7;
    case at::kFloat:
      return 8;
    case at::kDouble:
      return 9;
    case at::kComplexFloat:
      return 10;
    case at::kComplexDouble:
      return 11;
    default:
      TORCH_CHECK(false, "Unsupported WebGPU cast dtype ", dtype);
  }
}

void castInto(const Tensor& dst, const Tensor& src) {
  if (!dst.numel()) return;
  Layout input(src, true), output(dst, true);
  // Conjugation and negation are both involutions.
  int32_t flags[] = {src.is_neg() != dst.is_neg(),
                     src.is_conj() != dst.is_conj()};
  TORCH_CHECK(dispatch("castInto", &input, nullptr, &output,
                       castKind(src.scalar_type()), castKind(dst.scalar_type()),
                       flags, 2),
              "WebGPU cast failed");
}

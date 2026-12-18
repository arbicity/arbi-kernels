// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Python extension entry point for `arbi_kernels._C`.
// Importing this module loads all `TORCH_LIBRARY_FRAGMENT(arbi_kernels, ...)` ops.

#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "arbi-kernels compiled CUDA extension (torch.ops.arbi_kernels.*)";
}

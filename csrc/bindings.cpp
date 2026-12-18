// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// Python Stable ABI (cp313-abi3) extension entry point for `arbi_kernels._C`.
// Importing this module loads all `TORCH_LIBRARY_FRAGMENT(arbi_kernels, ...)` ops.

#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030D0000
#endif

#include <Python.h>

extern "C" {

static struct PyModuleDef arbi_kernels_c_module = {
    PyModuleDef_HEAD_INIT,
    "_C",
    "arbi-kernels compiled CUDA extension (torch.ops.arbi_kernels.*)",
    -1,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

PyMODINIT_FUNC PyInit__C(void) {
    return PyModule_Create(&arbi_kernels_c_module);
}

}  // extern "C"

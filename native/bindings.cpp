#include "search.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>

namespace py=pybind11;
PYBIND11_MODULE(_native,m) {
    using namespace vr;
    py::class_<Result>(m,"Result")
      .def_readonly("hits",&Result::hits)
      .def_readonly("visits",&Result::visits)
      .def_readonly("routes",&Result::routes)
      .def_readonly("candidates",&Result::candidates)
      .def_readonly("us",&Result::microseconds);
    py::class_<Index>(m,"Index")
      .def(py::init([](py::buffer packed,Row dims,std::string metric,Row lists,
                        Row iterations,std::uint64_t seed){
        auto view=packed.request();
        if (view.ndim!=1 || view.itemsize!=sizeof(float) || view.strides[0]!=sizeof(float) ||
            view.format!=py::format_descriptor<float>::format())
            throw std::invalid_argument("Expected flat contiguous native FP32");
        std::vector<float> owned(view.size);
        if (view.size) std::memcpy(owned.data(),view.ptr,view.size*sizeof(float));
        py::gil_scoped_release release;
        return Index(std::move(owned),dims,metric,lists,iterations,seed);
      }))
      .def("search",&Index::search,py::call_guard<py::gil_scoped_release>(),
           py::arg("query"),py::arg("k"),py::arg("probes"),py::arg("trace_limit")=0)
      .def_property_readonly("bytes",&Index::bytes)
      .def_property_readonly("assignments",&Index::assignments)
      .def_property_readonly("sizes",&Index::sizes);
    m.attr("compiler")=__VERSION__;
}

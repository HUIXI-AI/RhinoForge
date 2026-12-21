#include "qwen4_ple_rows.h"
#include <pybind11/numpy.h>

namespace py = pybind11;

void bind_qwen4_ple(py::module_& m) {
    using namespace qwen4_ple;
    using Indices = py::array_t<int64_t, py::array::c_style>;
    using Values = py::array_t<uint16_t, py::array::c_style>;
    py::class_<RowReader, std::shared_ptr<RowReader>>(m, "Qwen4RowReader")
        .def(py::init([](unsigned lanes) {
            if (!lanes || lanes > 16) throw py::value_error("expected 1..16 reader lanes");
            auto reader = std::make_shared<RowReader>(lanes);
            try {
                reader->start();
            } catch (const std::system_error& error) {
                if (error.code() != std::errc::resource_unavailable_try_again &&
                    error.code() != std::errc::not_enough_memory) throw;
                // The old reader joins any partially created pool. Lane
                // zero reads on the caller and needs no worker threads.
                return std::make_shared<RowReader>(1);
            }
            return reader;
        }))
        .def("read", [](RowReader& reader, int fd, const Indices& ids, const Values& lut,
                        Values& output, int64_t rows) {
            if (fd < 0 || rows <= 0 || rows > std::numeric_limits<off_t>::max() / int64_t(row_bytes)
                    || ids.size() <= 0 || ids.size() > 4096 * 16 || lut.size() != 256
                    || output.size() != ids.size() * static_cast<int64_t>(row_bytes))
                throw py::value_error("invalid Qwen4 lexical table read");
            const Batch batch{fd, ids.data(), lut.data(), output.mutable_data(),
                              static_cast<size_t>(ids.size()), rows};
            py::gil_scoped_release release;
            return reader.read(batch);
        }, py::arg("fd"), py::arg("ids").noconvert(), py::arg("lut").noconvert(),
           py::arg("output").noconvert(), py::arg("rows"));
}

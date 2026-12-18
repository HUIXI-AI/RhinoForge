#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {

constexpr size_t row_bytes = 128;

struct Batch {
    int fd;
    const int64_t* indices;
    const uint16_t* lut;
    uint16_t* output;
    size_t count;
    int64_t table_rows;
};

class RowReader {
public:
    explicit RowReader(unsigned lanes) : lanes_(lanes) {}

    void start() {
        for (unsigned lane = 1; lane < lanes_; ++lane)
            threads_.emplace_back(&RowReader::work, this, lane);
    }

    ~RowReader() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& thread : threads_) thread.join();
    }

    int read(const Batch& batch) {
        std::lock_guard<std::mutex> dispatch(dispatch_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            batch_ = batch;
            remaining_ = lanes_ - 1;
            error_.store(0, std::memory_order_relaxed);
            ++generation_;
        }
        ready_.notify_all();
        read_slice(batch, 0);
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, [this] { return remaining_ == 0; });
        return error_.load(std::memory_order_relaxed);
    }

private:
    void read_slice(const Batch& batch, unsigned lane) {
        uint8_t codes[row_bytes];
        const size_t end = batch.count * (lane + 1) / lanes_;
        for (size_t i = batch.count * lane / lanes_; i < end; ++i) {
            if (error_.load(std::memory_order_relaxed)) return;
            const int64_t row = batch.indices[i];
            if (row < 0 || row >= batch.table_rows) {
                error_ = EINVAL;
                return;
            }
            const off_t offset = static_cast<off_t>(row) * row_bytes;
            for (size_t filled = 0; filled < row_bytes;) {
                const ssize_t n = pread(batch.fd, codes + filled, row_bytes - filled, offset + filled);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    error_ = n == 0 ? EIO : errno;
                    return;
                }
                filled += static_cast<size_t>(n);
            }
            for (size_t col = 0; col < row_bytes; ++col)
                batch.output[i * row_bytes + col] = batch.lut[codes[col]];
        }
    }

    void work(unsigned lane) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || seen != generation_; });
            if (stopping_) return;
            seen = generation_;
            const Batch batch = batch_;
            lock.unlock();
            read_slice(batch, lane);
            lock.lock();
            if (--remaining_ == 0) finished_.notify_one();
        }
    }

    const unsigned lanes_;
    std::vector<std::thread> threads_;
    std::mutex mutex_, dispatch_mutex_;
    std::condition_variable ready_, finished_;
    Batch batch_{};
    std::atomic<int> error_{0};
    uint64_t generation_ = 0;
    unsigned remaining_ = 0;
    bool stopping_ = false;
};

}  // namespace


#include <pybind11/numpy.h>

namespace py = pybind11;

void bind_qwen4_ple(py::module_& m) {
    using Indices = py::array_t<int64_t, py::array::c_style>;
    using Values = py::array_t<uint16_t, py::array::c_style>;
    py::class_<RowReader>(m, "Qwen4RowReader")
        .def(py::init([](unsigned lanes) {
            if (!lanes || lanes > 16) throw py::value_error("expected 1..16 reader lanes");
            auto reader = std::make_unique<RowReader>(lanes);
            try {
                reader->start();
            } catch (const std::system_error& error) {
                if (error.code() != std::errc::resource_unavailable_try_again &&
                    error.code() != std::errc::not_enough_memory) throw;
                // The old reader joins any partially created pool. Lane
                // zero reads on the caller and needs no worker threads.
                return std::make_unique<RowReader>(1);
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

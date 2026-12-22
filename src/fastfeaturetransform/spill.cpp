#include "fastfeaturetransform/spill.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <system_error>

namespace fastfeaturetransform {
namespace {

thread_local std::shared_ptr<FitMemory> fit_memory;

[[noreturn]] void io_error(const std::string& operation, const std::string& path, int error) {
  throw Error("fit spill: " + operation + " '" + path +
              "': " + std::error_code(error, std::generic_category()).message());
}

void check_range(std::size_t offset, std::size_t length) {
  const auto maximum = static_cast<std::uintmax_t>(std::numeric_limits<off_t>::max());
  if (offset > maximum || length > maximum - offset) throw Error("fit spill: file offset overflow");
}

// A SpillFile grows by a third to a half of what it has, but by no more than
// 128 KiB: four pieces of 512 bytes, two of 1 KiB, two of 2 KiB and so on up to
// 64 KiB, and then 128 KiB each. So a small vector takes little room, and a
// large one can use the pieces that another one gave back.
constexpr std::size_t kSmallestPiece = 512;
constexpr std::size_t kPieceSizes = 9;
constexpr std::size_t kLargestPiece = kSmallestPiece << (kPieceSizes - 1);

// Which size a piece has: 0 for 512 bytes, 1 for 1 KiB and so on.
std::size_t size_index(std::size_t piece) { return std::clamp(piece / 2, std::size_t{1}, kPieceSizes) - 1; }

// Calls run(piece, offset in the piece, part of the bytes) for each piece that
// a range of a SpillFile reaches, in order. Each piece starts at a multiple of
// its size.
template <typename Byte, typename Run>
void for_each_piece(std::size_t offset, std::span<Byte> bytes, Run&& run) {
  while (!bytes.empty()) {
    const std::size_t size = std::clamp(std::bit_floor(offset) / 2, kSmallestPiece, kLargestPiece);
    const std::size_t doublings = static_cast<std::size_t>(std::countr_zero(size / kSmallestPiece));
    const std::size_t inside = offset % size;
    const std::size_t length = std::min(bytes.size(), size - inside);
    // From 1 KiB on, 2 * doublings + 2 pieces are smaller than this one, and
    // the first of its size starts at 2 * size.
    run(2 * doublings + offset / size, inside, bytes.first(length));
    bytes = bytes.subspan(length);
    offset += length;
  }
}

}  // namespace

struct FitMemory::Impl {
  explicit Impl(FitMemoryOptions value) : options(std::move(value)) {}
  FitMemoryOptions options;
  std::atomic<std::size_t> bytes{0}, peak{0}, files_created{0};
  std::atomic<std::size_t> fallback_bytes{0}, fallback_peak{0};

  // The temporary file, open while a SpillFile exists. The mutex guards all of
  // it. IO takes no lock: each SpillFile has pieces of its own, and the
  // descriptor stays the same for as long as one exists.
  mutable std::mutex mutex;
  std::size_t spill_files = 0;
  int fd = -1;
  std::string path;
  bool has_name = false;
  std::size_t end = 0;                                     // where the next new piece starts
  std::array<std::vector<std::size_t>, kPieceSizes> free;  // the places of each size to use again

  void open_file() {
    std::error_code error;
    const auto parent = options.temp_dir.empty() ? std::filesystem::temp_directory_path(error)
                                                 : std::filesystem::path(options.temp_dir);
    if (error) throw Error("fit spill: temporary directory: " + error.message());
    path = (parent / "fast-feature-transform-fit-XXXXXX").string();
    fd = ::mkostemp(path.data(), O_CLOEXEC);
    if (fd < 0) io_error("create temporary file in", parent.string(), errno);
    // The name goes at once, so that a killed process leaves nothing behind.
    // Where an open file cannot lose its name, close_file removes it.
    has_name = ::unlink(path.c_str()) != 0;
    files_created.fetch_add(1, std::memory_order_relaxed);
  }

  void close_file() noexcept {
    ::close(fd);
    fd = -1;
    if (has_name) ::unlink(path.c_str());
    end = 0;
    for (std::vector<std::size_t>& places : free) places.clear();
  }
};

FitMemory::FitMemory(FitMemoryOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}

// Each SpillFile holds the context alive, so the file is closed by now.
FitMemory::~FitMemory() noexcept = default;

const FitMemoryOptions& FitMemory::options() const { return impl_->options; }
std::size_t FitMemory::bytes_in_memory() const { return impl_->bytes.load(std::memory_order_relaxed); }
std::size_t FitMemory::peak_bytes_in_memory() const { return impl_->peak.load(std::memory_order_relaxed); }
std::size_t FitMemory::fallback_bytes_in_memory() const {
  return impl_->fallback_bytes.load(std::memory_order_relaxed);
}
std::size_t FitMemory::peak_fallback_bytes_in_memory() const {
  return impl_->fallback_peak.load(std::memory_order_relaxed);
}
std::size_t FitMemory::spill_files_created() const { return impl_->files_created.load(std::memory_order_relaxed); }

int FitMemory::temp_file() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->fd;
}

bool FitMemory::try_reserve(std::size_t bytes) {
  auto current = impl_->bytes.load(std::memory_order_relaxed);
  for (;;) {
    if (bytes > impl_->options.memory_limit - current) return false;
    if (impl_->bytes.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed)) break;
  }
  const auto reserved = current + bytes;
  auto peak = impl_->peak.load(std::memory_order_relaxed);
  while (peak < reserved && !impl_->peak.compare_exchange_weak(peak, reserved, std::memory_order_relaxed)) {
  }
  return true;
}

void FitMemory::release(std::size_t bytes) noexcept { impl_->bytes.fetch_sub(bytes, std::memory_order_relaxed); }

void FitMemory::reserve_fallback(std::size_t bytes) {
  auto current = impl_->fallback_bytes.load(std::memory_order_relaxed);
  for (;;) {
    if (bytes > std::numeric_limits<std::size_t>::max() - current) throw Error("fit spill: IO buffer size overflow");
    if (impl_->fallback_bytes.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed)) break;
  }
  const auto reserved = current + bytes;
  auto peak = impl_->fallback_peak.load(std::memory_order_relaxed);
  while (peak < reserved && !impl_->fallback_peak.compare_exchange_weak(peak, reserved, std::memory_order_relaxed)) {
  }
}

void FitMemory::release_fallback(std::size_t bytes) noexcept {
  impl_->fallback_bytes.fetch_sub(bytes, std::memory_order_relaxed);
}

void FitMemory::open_spill() {
  std::lock_guard lock(impl_->mutex);
  if (impl_->spill_files == 0) impl_->open_file();
  ++impl_->spill_files;
}

void FitMemory::close_spill(const std::vector<std::size_t>& pieces) noexcept {
  std::lock_guard lock(impl_->mutex);
  try {
    for (std::size_t piece = 0; piece < pieces.size(); ++piece) {
      impl_->free[size_index(piece)].push_back(pieces[piece]);
    }
  } catch (const std::bad_alloc&) {
    // Without memory for the list, a place stays unused until the file closes.
  }
  if (--impl_->spill_files == 0) impl_->close_file();
}

std::size_t FitMemory::take_piece(std::size_t piece) {
  std::lock_guard lock(impl_->mutex);
  std::vector<std::size_t>& places = impl_->free[size_index(piece)];
  if (!places.empty()) {
    const std::size_t place = places.back();
    places.pop_back();
    return place;
  }
  const std::size_t place = impl_->end;
  const std::size_t size = kSmallestPiece << size_index(piece);
  check_range(place, size);
  impl_->end += size;
  return place;
}

void FitMemory::read_at(std::size_t place, std::span<std::byte> bytes) const {
  while (!bytes.empty()) {
    const auto length = std::min(bytes.size(), std::size_t{1} << 30);
    const auto result = ::pread(impl_->fd, bytes.data(), length, static_cast<off_t>(place));
    if (result < 0) {
      if (errno == EINTR) continue;
      io_error("read", impl_->path, errno);
    }
    if (result == 0) throw Error("fit spill: unexpected end of file reading '" + impl_->path + "'");
    bytes = bytes.subspan(static_cast<std::size_t>(result));
    place += static_cast<std::size_t>(result);
  }
}

void FitMemory::write_at(std::size_t place, std::span<const std::byte> bytes) {
  while (!bytes.empty()) {
    const auto length = std::min(bytes.size(), std::size_t{1} << 30);
    const auto result = ::pwrite(impl_->fd, bytes.data(), length, static_cast<off_t>(place));
    if (result < 0) {
      if (errno == EINTR) continue;
      io_error("write", impl_->path, errno);
    }
    if (result == 0) throw Error("fit spill: zero-byte write to '" + impl_->path + "'");
    bytes = bytes.subspan(static_cast<std::size_t>(result));
    place += static_cast<std::size_t>(result);
  }
}

std::shared_ptr<FitMemory> current_fit_memory() {
  if (fit_memory) return fit_memory;
  static const auto fallback = std::make_shared<FitMemory>();
  return fallback;
}

FitMemoryScope::FitMemoryScope(std::shared_ptr<FitMemory> memory) : previous_(std::move(fit_memory)) {
  fit_memory = std::move(memory);
}
FitMemoryScope::~FitMemoryScope() { fit_memory = std::move(previous_); }

SpillFile::SpillFile(std::shared_ptr<FitMemory> memory) : memory_(std::move(memory)) { memory_->open_spill(); }
SpillFile::~SpillFile() { memory_->close_spill(pieces_); }

void SpillFile::read(std::size_t offset, std::span<std::byte> bytes) const {
  check_range(offset, bytes.size());
  for_each_piece(offset, bytes, [&](std::size_t piece, std::size_t inside, std::span<std::byte> part) {
    if (piece >= pieces_.size()) throw Error("fit spill: read past the end of a buffer");
    memory_->read_at(pieces_[piece] + inside, part);
  });
}

void SpillFile::write(std::size_t offset, std::span<const std::byte> bytes) {
  check_range(offset, bytes.size());
  for_each_piece(offset, bytes, [&](std::size_t piece, std::size_t inside, std::span<const std::byte> part) {
    while (pieces_.size() <= piece) pieces_.push_back(memory_->take_piece(pieces_.size()));
    memory_->write_at(pieces_[piece] + inside, part);
  });
}

}  // namespace fastfeaturetransform

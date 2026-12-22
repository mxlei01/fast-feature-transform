// Explicit C++ tests for Parquet I/O: content sniffing, the write_part ->
// ParquetSource round trip, projection, empty row groups, list shapes,
// timestamps, dictionary indices, the dictionary entries a batch keeps,
// cross-file schema validation, PartWriter (its write buffer and dictionary
// page limit included), and MemmapSink.

#include "fastfeaturetransform/io.hpp"

#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/builder_decimal.h>
#include <arrow/array/builder_nested.h>
#include <arrow/array/builder_primitive.h>
#include <arrow/array/data.h>
#include <arrow/array/util.h>
#include <arrow/buffer.h>
#include <arrow/extension/opaque.h>
#include <arrow/extension_type.h>
#include <arrow/io/file.h>
#include <arrow/memory_pool.h>
#include <arrow/table.h>
#include <arrow/type.h>
#include <arrow/type_traits.h>
#include <arrow/util/binary_view_util.h>
#include <arrow/util/bit_util.h>
#include <arrow/util/decimal.h>
#include <parquet/arrow/writer.h>
#include <parquet/column_page.h>
#include <parquet/column_reader.h>
#include <parquet/encoding.h>
#include <parquet/file_reader.h>
#include <parquet/metadata.h>
#include <parquet/page_index.h>
#include <parquet/properties.h>
#include <parquet/statistics.h>
#include <parquet/types.h>
#include <sys/resource.h>
#include <sys/stat.h>

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fastfeaturetransform/kernels/dictionary_test_support.hpp"
#include "fastfeaturetransform/test_support.hpp"

namespace fft = fastfeaturetransform;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::EndsWith;
using Catch::Matchers::Equals;
using Catch::Matchers::StartsWith;
using fft::testing::bool_column;
using fft::testing::f64_column;
using fft::testing::indices_with_garbage;
using fft::testing::make_batch;
using fft::testing::numeric_column;
using fft::testing::read_task;
using fft::testing::TempDir;
using fft::testing::utf8_column;

namespace {

std::string part(const TempDir& dir, int index) {
  return (dir.path / ("part-0000" + std::to_string(index) + ".parquet")).string();
}

std::string file_contents(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  REQUIRE(file.good());
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// An uncompressed file whose string column holds "a", "b" and "c" in runs of
// 16, twice: one data page, whose dictionary indices are six run-length
// encoded runs. `runs` replaces them, to point rows outside the three-entry
// dictionary as a corrupt file would; Arrow's writer will not write such
// indices itself.
std::string dictionary_file(const TempDir& dir, const std::string& name, const std::string& runs) {
  std::vector<std::optional<std::string>> values;
  for (int copy = 0; copy < 2; ++copy) {
    for (const char* value : {"a", "b", "c"}) values.insert(values.end(), 16, value);
  }
  const auto table = arrow::Table::Make(arrow::schema({arrow::field("c", arrow::utf8())}), {utf8_column(values)});
  const std::string path = (dir.path / (name + ".parquet")).string();
  auto output = arrow::io::FileOutputStream::Open(path);
  REQUIRE(output.ok());
  parquet::WriterProperties::Builder properties;
  properties.compression(parquet::Compression::UNCOMPRESSED)
      ->disable_statistics()
      ->data_page_version(parquet::ParquetDataPageVersion::V1);
  REQUIRE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *output, 1024, properties.build()).ok());
  REQUIRE((*output)->Close().ok());
  std::string bytes = file_contents(path);
  // Bit width 2, then runs of 16 (header 0x20) of the indices 0, 1, 2, 0, 1, 2.
  const std::string written("\x02\x20\x00\x20\x01\x20\x02\x20\x00\x20\x01\x20\x02", 13);
  const std::size_t at = bytes.find(written);
  REQUIRE(at != std::string::npos);
  REQUIRE(bytes.find(written, at + 1) == std::string::npos);
  REQUIRE(runs.size() <= written.size());
  bytes.replace(at, runs.size(), runs);
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  REQUIRE(file.good());
  return path;
}

// A copy of the file at `path`, written to `damaged`, whose dictionary page
// for leaf column `leaf` of row group 0 declares 12 entries instead of 13: the
// reader keeps all but the last entry, so the rows that use it point past the
// dictionary. In Thrift's compact encoding the dictionary page header (field
// 7 of the page header, a struct: 0x4c) opens with num_values (field 1, an
// i32: 0x15) as a zigzag varint, which is 0x1a for 13 and 0x18 for 12.
void drop_last_dictionary_entry(const std::string& path, int leaf, const std::string& damaged) {
  std::size_t start = 0;
  std::size_t end = 0;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::unique_ptr<parquet::RowGroupMetaData> group = file->metadata()->RowGroup(0);
    const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = group->ColumnChunk(leaf);
    REQUIRE(chunk->has_dictionary_page());
    start = static_cast<std::size_t>(chunk->dictionary_page_offset());
    end = static_cast<std::size_t>(chunk->data_page_offset());
  }
  std::string bytes = file_contents(path);
  const std::string field("\x4c\x15\x1a", 3);
  const std::size_t at = bytes.find(field, start);
  REQUIRE(at < end);
  REQUIRE(at + field.size() <= end);
  REQUIRE(bytes.find(field, at + 1) >= end);
  bytes[at + 2] = '\x18';
  std::ofstream file(damaged, std::ios::binary | std::ios::trunc);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  REQUIRE(file.good());
}

// Runs `action` while this process can grow no file past `bytes`, and
// returns the message of the fft::Error it throws, or an empty string when it
// throws none. A write past the limit fails with EFBIG, which stages a disk
// that refuses the write; the signal sent with it is ignored meanwhile.
// Nothing is asserted while the limit holds, because it also binds a file
// that Catch2 reports to.
std::string error_under_file_size_limit(rlim_t bytes, const std::function<void()>& action) {
  rlimit original{};
  REQUIRE(getrlimit(RLIMIT_FSIZE, &original) == 0);
  struct Restore {
    rlimit limit;
    void (*handler)(int);
    ~Restore() {
      setrlimit(RLIMIT_FSIZE, &limit);
      std::signal(SIGXFSZ, handler);
    }
  } restore{original, std::signal(SIGXFSZ, SIG_IGN)};
  rlimit lowered = original;
  lowered.rlim_cur = bytes;
  if (setrlimit(RLIMIT_FSIZE, &lowered) != 0) return "the file size limit could not be set";
  try {
    action();
  } catch (const fft::Error& error) {
    return error.message;
  }
  return "";
}

// `rows` doubles that Snappy cannot shrink, so a page of them takes 8 bytes a
// value in the file.
std::vector<double> incompressible_doubles(std::size_t rows, uint64_t seed) {
  std::vector<double> values(rows);
  uint64_t state = seed;
  for (double& value : values) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    value = static_cast<double>(state >> 11) / 9007199254740992.0;  // 53 random bits in [0, 1)
  }
  return values;
}

// An i64 column whose row `r` holds `value(r)`.
std::shared_ptr<arrow::Array> i64_column(int64_t rows, const std::function<int64_t(int64_t)>& value) {
  arrow::Int64Builder builder;
  for (int64_t row = 0; row < rows; ++row) (void)builder.Append(value(row));
  std::shared_ptr<arrow::Array> array;
  (void)builder.Finish(&array);
  return array;
}

// A column of `rows` values of a numeric Arrow type, cycling through 0 to 6.
template <typename ArrowType>
std::shared_ptr<arrow::Array> cycling_column(int64_t rows) {
  arrow::NumericBuilder<ArrowType> builder;
  for (int64_t row = 0; row < rows; ++row) (void)builder.Append(static_cast<typename ArrowType::c_type>(row % 7));
  std::shared_ptr<arrow::Array> array;
  (void)builder.Finish(&array);
  return array;
}

// What the pages of one column chunk hold: the entries of its dictionary
// page, and how many values its data pages store as dictionary indices and
// how many plain.
struct ChunkPages {
  int64_t dictionary_entries = 0;
  int64_t index_values = 0;
  int64_t plain_values = 0;
};

ChunkPages chunk_pages(const std::string& path, int column) {
  const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
  REQUIRE(file->metadata()->num_row_groups() == 1);
  const std::shared_ptr<parquet::RowGroupReader> group = file->RowGroup(0);
  const std::unique_ptr<parquet::PageReader> pages = group->GetColumnPageReader(column);
  ChunkPages out;
  while (const std::shared_ptr<parquet::Page> page = pages->NextPage()) {
    if (page->type() == parquet::PageType::DICTIONARY_PAGE) {
      out.dictionary_entries += static_cast<const parquet::DictionaryPage&>(*page).num_values();
    } else if (page->type() == parquet::PageType::DATA_PAGE || page->type() == parquet::PageType::DATA_PAGE_V2) {
      const auto& data = static_cast<const parquet::DataPage&>(*page);
      if (data.encoding() == parquet::Encoding::PLAIN) {
        out.plain_values += data.num_values();
      } else if (data.encoding() == parquet::Encoding::RLE_DICTIONARY ||
                 data.encoding() == parquet::Encoding::PLAIN_DICTIONARY) {
        out.index_values += data.num_values();
      }
    }
  }
  return out;
}

// The strings of a part's first column, or of the lists that column holds, in
// order; nullopt for a null.
std::vector<std::optional<std::string>> read_strings(const std::string& path) {
  std::vector<std::optional<std::string>> out;
  auto source = fft::open_source({path});
  for (std::size_t task = 0; task < source->plan_tasks().size(); ++task) {
    const fft::Batch batch = read_task(*source, task);
    std::shared_ptr<arrow::Array> strings = batch.cols[0];
    if (strings->type_id() == arrow::Type::LIST) strings = static_cast<const arrow::ListArray&>(*strings).values();
    const auto& column = static_cast<const arrow::DictionaryArray&>(*strings);
    const auto& words = static_cast<const arrow::StringArray&>(*column.dictionary());
    for (int64_t row = 0; row < column.length(); ++row) {
      if (column.IsNull(row)) {
        out.emplace_back(std::nullopt);
      } else {
        out.emplace_back(words.GetString(column.GetValueIndex(row)));
      }
    }
  }
  return out;
}

}  // namespace

TEST_CASE("open_source rejects non-parquet content by magic bytes") {
  TempDir dir;
  std::string fake = (dir.path / "fake.parquet").string();
  std::ofstream(fake) << "not parquet at all";
  REQUIRE_THROWS_WITH(fft::open_source({fake}), ContainsSubstring("not a Parquet file"));
}

TEST_CASE("open_source names missing paths, directories, and empty files") {
  TempDir dir;
  REQUIRE_THROWS_WITH(fft::open_source({(dir.path / "nope.parquet").string()}), ContainsSubstring("no such file"));
  REQUIRE_THROWS_WITH(fft::open_source({dir.path.string()}), ContainsSubstring("is a directory"));
  std::string empty = (dir.path / "empty.parquet").string();
  std::ofstream(empty).close();
  REQUIRE_THROWS_WITH(fft::open_source({empty}), ContainsSubstring("file is empty"));
}

TEST_CASE("write_part then ParquetSource round-trips schema, tasks, and rows") {
  TempDir dir;
  fft::write_part(dir.path.string(), 0,
                  make_batch({"device", "price"}, {utf8_column({"mob", "desk"}), f64_column({1.5, 2.5})}));
  auto source = fft::open_source({part(dir, 0)});

  REQUIRE(source->schema().cols == fft::Schema{{{"device", "utf8"}, {"price", "f64"}}}.cols);
  REQUIRE(source->plan_tasks().size() == 1);

  fft::Batch batch = read_task(*source, 0);
  REQUIRE(batch.rows == 2);
  // utf8 columns arrive dictionary-encoded: the reader requests Parquet's own
  // dictionaries so kernels can encode per entry instead of per row.
  std::string encodings;
  const std::unique_ptr<parquet::ParquetFileReader> raw = parquet::ParquetFileReader::OpenFile(part(dir, 0));
  const std::unique_ptr<parquet::RowGroupMetaData> row_group = raw->metadata()->RowGroup(0);
  const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(0);
  for (parquet::Encoding::type encoding : chunk->encodings()) {
    encodings += std::to_string(static_cast<int>(encoding)) + " ";
  }
  INFO("device column page encodings: " << encodings);
  REQUIRE(batch.cols[0]->type_id() == arrow::Type::DICTIONARY);
  const auto& device = static_cast<const arrow::DictionaryArray&>(*batch.cols[0]);
  const auto& dictionary = static_cast<const arrow::StringArray&>(*device.dictionary());
  REQUIRE(dictionary.GetString(device.GetValueIndex(0)) == "mob");
  REQUIRE(dictionary.GetString(device.GetValueIndex(1)) == "desk");
  REQUIRE_FALSE(std::filesystem::exists(part(dir, 0) + ".tmp"));  // renamed into place
}

TEST_CASE("a reader decodes only the projected columns") {
  TempDir dir;
  fft::write_part(
      dir.path.string(), 0,
      make_batch({"device", "price", "extra"}, {utf8_column({"mob"}), f64_column({1.5}), utf8_column({"unused"})}));
  auto source = fft::open_source({part(dir, 0)});
  std::vector<std::string> columns{"price"};
  fft::Batch batch = read_task(*source, 0, &columns);
  REQUIRE(batch.names == std::vector<std::string>{"price"});
  REQUIRE(batch.rows == 1);
  std::vector<std::string> missing{"nope"};
  REQUIRE_THROWS_WITH(source->readers(1, &missing), ContainsSubstring("column 'nope' not found"));
}

TEST_CASE("fit readers stream projected row groups in bounded ordered batches") {
  TempDir dir;
  std::vector<std::optional<double>> numbers;
  std::vector<std::optional<std::string>> labels;
  for (int i = 0; i < 103; ++i) {
    numbers.emplace_back(i % 7 == 0 ? std::nullopt : std::optional<double>{static_cast<double>(i)});
    labels.emplace_back(i % 2 == 0 ? "a" : "b");
  }
  fft::write_part(
      dir.path.string(), 0,
      make_batch({"label", "x"}, {utf8_column(labels), fft::testing::numeric_column<arrow::DoubleType>(numbers)}));
  auto source = fft::open_source({part(dir, 0)});
  std::vector<std::string> projected{"x"};
  auto readers = source->readers(1, &projected);
  std::size_t offset = 0;
  std::size_t batches = 0;
  readers[0]->read_batches(source->plan_tasks()[0], 11, [&](fft::Batch batch) {
    REQUIRE(batch.names == projected);
    REQUIRE(batch.rows > 0);
    REQUIRE(batch.rows <= 11);
    const auto& values = static_cast<const arrow::DoubleArray&>(*batch.cols[0]);
    for (int64_t row = 0; row < batch.rows; ++row) {
      REQUIRE(values.IsNull(row) == !numbers[offset].has_value());
      if (numbers[offset]) REQUIRE(values.Value(row) == *numbers[offset]);
      ++offset;
    }
    ++batches;
  });
  REQUIRE(offset == numbers.size());
  REQUIRE(batches == 10);
  REQUIRE_THROWS_WITH(readers[0]->read_batches(source->plan_tasks()[0], 0, [](fft::Batch) {}),
                      ContainsSubstring("batch_size"));
}

TEST_CASE("fit readers preserve empty row group schema and callback errors") {
  TempDir dir;
  fft::write_part(dir.path.string(), 0, make_batch({"x"}, {f64_column({})}));
  auto source = fft::open_source({part(dir, 0)});
  auto readers = source->readers(1, nullptr);
  unsigned calls = 0;
  readers[0]->read_batches(source->plan_tasks()[0], 3, [&](fft::Batch batch) {
    REQUIRE(batch.rows == 0);
    REQUIRE(batch.names == std::vector<std::string>{"x"});
    REQUIRE(batch.cols[0]->type_id() == arrow::Type::DOUBLE);
    ++calls;
  });
  REQUIRE(calls == 1);
  REQUIRE_THROWS_WITH(
      readers[0]->read_batches(source->plan_tasks()[0], 3, [](fft::Batch) { throw fft::Error("consumer failed"); }),
      ContainsSubstring("consumer failed"));
}

TEST_CASE("worker readers retain their projection while switching files independently") {
  TempDir dir;
  fft::write_part(
      dir.path.string(), 0,
      make_batch({"unused", "x", "y"}, {utf8_column({"a", "b"}), f64_column({1.0, 2.0}), f64_column({10.0, 20.0})}));
  fft::write_part(dir.path.string(), 1,
                  make_batch({"unused", "x", "y"}, {utf8_column({"c"}), f64_column({3.0}), f64_column({30.0})}));
  auto source = fft::open_source({part(dir, 0), part(dir, 1)});
  std::vector<std::string> projection{"y", "x", "y"};
  auto readers = source->readers(2, &projection);
  projection = {"unused"};  // a reader owns the compiled snapshot, not this caller's vector
  // Each task holds fewer than 8 rows, so it arrives as one batch.
  const auto read = [&](std::size_t worker, std::size_t task) {
    fft::Batch whole;
    readers[worker]->read_batches(source->plan_tasks()[task], 8, [&](fft::Batch batch) { whole = std::move(batch); });
    return whole;
  };
  fft::Batch retained = read(0, 0);
  REQUIRE(retained.names == std::vector<std::string>{"x", "y"});
  REQUIRE(retained.rows == 2);
  for (const std::size_t worker : {0U, 1U}) {
    for (const std::size_t task : {1U, 1U, 0U, 1U, 0U}) {
      fft::Batch batch = read(worker, task);
      REQUIRE(batch.names == std::vector<std::string>{"x", "y"});
      REQUIRE(batch.rows == (task == 0 ? 2 : 1));
      REQUIRE(static_cast<const arrow::DoubleArray&>(*batch.cols[0]).Value(0) == (task == 0 ? 1.0 : 3.0));
      REQUIRE(static_cast<const arrow::DoubleArray&>(*batch.cols[1]).Value(0) == (task == 0 ? 10.0 : 30.0));
    }
  }
  REQUIRE(static_cast<const arrow::DoubleArray&>(*retained.cols[0]).Value(1) == 2.0);
}

TEST_CASE("a zero-row row group reads back as an empty batch") {
  TempDir dir;
  fft::write_part(dir.path.string(), 0, make_batch({"device", "price"}, {utf8_column({}), f64_column({})}));
  auto source = fft::open_source({part(dir, 0)});
  REQUIRE(source->plan_tasks().size() == 1);
  fft::Batch batch = read_task(*source, 0);
  REQUIRE(batch.rows == 0);
  REQUIRE(batch.names == std::vector<std::string>{"device", "price"});
  REQUIRE(batch.cols[0]->length() == 0);
}

namespace {

// A list<float> column with one list per entry; nullopt is a null row.
template <typename Builder = arrow::ListBuilder>
std::shared_ptr<arrow::Array> float_lists(const std::vector<std::optional<std::vector<float>>>& rows) {
  auto values = std::make_shared<arrow::FloatBuilder>();
  Builder builder(arrow::default_memory_pool(), values);
  for (const auto& row : rows) {
    if (!row) {
      REQUIRE(builder.AppendNull().ok());
      continue;
    }
    REQUIRE(builder.Append().ok());
    REQUIRE(values->AppendValues(*row).ok());
  }
  std::shared_ptr<arrow::Array> out;
  REQUIRE(builder.Finish(&out).ok());
  return out;
}

}  // namespace

TEST_CASE("ParquetSource reports what its footers show of each list column of plain values") {
  TempDir dir;
  // One list of one list per row: two floats a row, but no list of plain values.
  const auto offsets = numeric_column<arrow::Int32Type>({0, 1, 2});
  const auto nested = [&](float first) {
    return *arrow::ListArray::FromArrays(*offsets, *float_lists({{{first, first}}, {{first, first}}}));
  };
  fft::PartWriter writer(dir.path.string(), 0, 4);
  for (const float first : {0.0f, 4.0f}) {
    writer.append(make_batch({"emb", "ragged", "nested", "x"},
                             {float_lists({{{first, first + 1}}, {{first + 2, first + 3}}}),
                              float_lists({{{first}}, {{first, first}}}), nested(first), f64_column({first, first})}));
  }
  const std::string even = writer.finish();
  const auto source = fft::open_source({even});
  // Tags stay the Arrow types; the shapes carry the counts.
  REQUIRE(source->schema().cols == fft::Schema{{{"emb", "list<element: float>"},
                                                {"ragged", "list<element: float>"},
                                                {"nested", "list<element: list<element: float>>"},
                                                {"x", "f64"}}}
                                       .cols);
  const fft::ListShape* emb = source->list_shape("emb");
  REQUIRE(emb != nullptr);
  REQUIRE(std::tuple{emb->element, emb->average, emb->width} == std::tuple{std::string("f32"), 2.0, int64_t{2}});
  const fft::ListShape* ragged = source->list_shape("ragged");
  REQUIRE(ragged != nullptr);
  REQUIRE(std::tuple{ragged->average, ragged->width} == std::tuple{1.5, int64_t{0}});
  REQUIRE(source->list_shape("nested") == nullptr);
  REQUIRE(source->list_shape("x") == nullptr);

  // Across files whose vectors differ in length, the average pools every row
  // (11 values over 5 rows) and the width is 0.
  const std::string wider = fft::write_part(
      dir.path.string(), 1,
      make_batch({"emb", "ragged", "nested", "x"},
                 {float_lists({{{1, 2, 3}}}), float_lists({{{1}}}),
                  *arrow::ListArray::FromArrays(*numeric_column<arrow::Int32Type>({0, 1}), *float_lists({{{1, 1}}})),
                  f64_column({1})}));
  const auto both = fft::open_source({even, wider});
  REQUIRE(std::tuple{both->list_shape("emb")->average, both->list_shape("emb")->width} ==
          std::tuple{11.0 / 5, int64_t{0}});
}

TEST_CASE("MemmapSink writes plain lists whose rows hold the field's size, and refuses any other list") {
  TempDir dir;
  const fft::Schema schema{{{"v", "f32[2]"}}};
  {
    fft::MemmapSink sink(dir.path.string(), schema, {3});
    // A slice, so its rows start past the child's first values.
    sink.write_slice(0, 0, make_batch({"v"}, {float_lists({{{9, 9}}, {{1, 2}}, {{3, 4}}})->Slice(1, 2)}));
    sink.write_slice(0, 2, make_batch({"v"}, {float_lists<arrow::LargeListBuilder>({{{5, 6}}})}));
    sink.finish();
  }
  std::vector<float> written(6);
  std::ifstream(fft::MemmapSink::data_path(dir.path.string()), std::ios::binary)
      .read(reinterpret_cast<char*>(written.data()), 6 * sizeof(float));
  REQUIRE(written == std::vector<float>{1, 2, 3, 4, 5, 6});

  fft::MemmapSink sink(dir.path.string(), schema, {2});
  REQUIRE_THROWS_WITH(sink.write(0, make_batch({"v"}, {float_lists({{{1, 2}}, {{3}}})})),
                      ContainsSubstring("memmap: column 'v': row 1 holds a list of 1, and a vector field needs 2"));
  REQUIRE_THROWS_WITH(sink.write(0, make_batch({"v"}, {float_lists({{{1, 2}}, std::nullopt})})),
                      ContainsSubstring("memmap: column 'v' has a null at row 1"));
  const auto doubles =
      *arrow::ListArray::FromArrays(*numeric_column<arrow::Int32Type>({0, 2, 4}), *f64_column({1, 2, 3, 4}));
  REQUIRE_THROWS_WITH(sink.write(0, make_batch({"v"}, {doubles})),
                      ContainsSubstring("is list<item: double>, expected f32[2]"));
  sink.abandon();
  REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"v", "list<element: float>"}}}, {1})),
                      ContainsSubstring("the same number in every row, with no null or empty row"));
  REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"v", "list<element: float>"}}}, {0, 0})),
                      ContainsSubstring("the input has no rows to show how many values its vectors hold"));
  // A vector of strings is not a column an encoder takes, so the message does
  // not suggest encoding it.
  REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"v", "utf8[2]"}}}, {1})),
                      ContainsSubstring("memmap: column 'v' is utf8[2], which cannot be written to a memmap"));
}

namespace {

std::vector<std::optional<int64_t>> int64_values(const arrow::Array& column) {
  REQUIRE(column.type_id() == arrow::Type::INT64);
  const auto& values = static_cast<const arrow::Int64Array&>(column);
  std::vector<std::optional<int64_t>> out;
  for (int64_t row = 0; row < values.length(); ++row) {
    out.push_back(values.IsNull(row) ? std::nullopt : std::optional<int64_t>(values.Value(row)));
  }
  return out;
}

}  // namespace

TEST_CASE("timestamp columns enter the engine as int64 epoch microseconds") {
  using arrow::TimeUnit;
  using fft::testing::timestamp_column;
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  const auto list = arrow::fixed_size_list(arrow::timestamp(TimeUnit::MILLI), 2);
  const auto schema = arrow::schema({arrow::field("s", arrow::timestamp(TimeUnit::SECOND)),
                                     arrow::field("ns", arrow::timestamp(TimeUnit::NANO, "America/New_York")),
                                     arrow::field("d", arrow::date32()), arrow::field("pair", list)});
  REQUIRE(fft::schema_from_arrow(*schema, "test").cols ==
          fft::Schema{{{"s", "i64"}, {"ns", "i64"}, {"d", "date32[day]"}, {"pair", "timestamp[ms][2]"}}}.cols);

  const auto us = timestamp_column(TimeUnit::MICRO, {5, std::nullopt, -7});
  const auto input = arrow::RecordBatch::Make(
      arrow::schema({arrow::field("s", arrow::timestamp(TimeUnit::SECOND)),
                     arrow::field("ms", arrow::timestamp(TimeUnit::MILLI, "UTC")),
                     arrow::field("us", arrow::timestamp(TimeUnit::MICRO)),
                     arrow::field("ns", arrow::timestamp(TimeUnit::NANO))}),
      3,
      {timestamp_column(TimeUnit::SECOND, {1, -1, std::nullopt}), timestamp_column(TimeUnit::MILLI, {1, -1, 0}, "UTC"),
       us, timestamp_column(TimeUnit::NANO, {1'500, -1'500, -1})});
  const fft::Batch batch = fft::batch_from_arrow(*input);
  REQUIRE(int64_values(*batch.cols[0]) == std::vector<std::optional<int64_t>>{1'000'000, -1'000'000, std::nullopt});
  REQUIRE(int64_values(*batch.cols[1]) == std::vector<std::optional<int64_t>>{1'000, -1'000, 0});
  REQUIRE(int64_values(*batch.cols[2]) == std::vector<std::optional<int64_t>>{5, std::nullopt, -7});
  REQUIRE(batch.cols[2]->data()->buffers[1] == us->data()->buffers[1]);  // the same buffer, viewed as int64
  REQUIRE(int64_values(*batch.cols[3]) == std::vector<std::optional<int64_t>>{1, -2, -1});  // floored

  // A slice keeps its offset, in the shared buffer and in a rescaled one.
  const fft::Batch sliced = fft::batch_from_arrow(*input->Slice(1, 2));
  REQUIRE(int64_values(*sliced.cols[0]) == std::vector<std::optional<int64_t>>{-1'000'000, std::nullopt});
  REQUIRE(int64_values(*sliced.cols[2]) == std::vector<std::optional<int64_t>>{std::nullopt, -7});
  REQUIRE(int64_values(*sliced.cols[3]) == std::vector<std::optional<int64_t>>{-2, -1});

  // A dictionary of timestamps decodes to plain int64; a null index and a
  // null dictionary entry both read as null.
  const auto dictionary =
      *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::timestamp(TimeUnit::MILLI)),
                                          numeric_column<arrow::Int32Type>({1, std::nullopt, 0, 2, 1}),
                                          timestamp_column(TimeUnit::MILLI, {3, -4, std::nullopt}));
  const auto decoded = fft::batch_from_arrow(
      *arrow::RecordBatch::Make(arrow::schema({arrow::field("t", dictionary->type())}), 5, {dictionary}));
  REQUIRE(int64_values(*decoded.cols[0]) ==
          std::vector<std::optional<int64_t>>{-4'000, std::nullopt, 3'000, std::nullopt, -4'000});
  const auto dictionary_batch =
      arrow::RecordBatch::Make(arrow::schema({arrow::field("t", dictionary->type())}), 5, {dictionary});
  REQUIRE(int64_values(*fft::batch_from_arrow(*dictionary_batch->Slice(1, 3)).cols[0]) ==
          std::vector<std::optional<int64_t>>{std::nullopt, 3'000, std::nullopt});
  // Only the entries that rows use are rescaled: an unused one beyond the range is no error.
  const auto far_entries = timestamp_column(TimeUnit::SECOND, {0, kMax});
  const auto unused =
      *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::timestamp(TimeUnit::SECOND)),
                                          numeric_column<arrow::Int32Type>({0, 0}), far_entries);
  REQUIRE(int64_values(*fft::batch_from_arrow(
                            *arrow::RecordBatch::Make(arrow::schema({arrow::field("t", unused->type())}), 2, {unused}))
                            .cols[0]) == std::vector<std::optional<int64_t>>{0, 0});
  const auto used =
      *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::timestamp(TimeUnit::SECOND)),
                                          numeric_column<arrow::Int32Type>({0, 1}), far_entries);
  REQUIRE_THROWS_WITH(
      fft::batch_from_arrow(*arrow::RecordBatch::Make(arrow::schema({arrow::field("t", used->type())}), 2, {used})),
      ContainsSubstring("outside the range"));

  // A list of timestamps is left as it is.
  arrow::FixedSizeListBuilder pairs(
      arrow::default_memory_pool(),
      std::make_shared<arrow::TimestampBuilder>(arrow::timestamp(TimeUnit::MILLI), arrow::default_memory_pool()), 2);
  REQUIRE(pairs.Append().ok());
  REQUIRE(static_cast<arrow::TimestampBuilder*>(pairs.value_builder())->AppendValues(std::vector<int64_t>{1, 2}).ok());
  const auto listed = fft::batch_from_arrow(
      *arrow::RecordBatch::Make(arrow::schema({arrow::field("pair", list)}), 1, {*pairs.Finish()}));
  REQUIRE(listed.cols[0]->type()->Equals(*list));

  // Seconds and milliseconds outside the microsecond range are refused, not wrapped.
  for (const auto& [unit, scale] : {std::pair{TimeUnit::SECOND, 1'000'000}, std::pair{TimeUnit::MILLI, 1'000}}) {
    for (const int64_t value : {kMax / scale + 1, -(kMax / scale) - 1}) {
      const auto far = arrow::RecordBatch::Make(arrow::schema({arrow::field("far", arrow::timestamp(unit))}), 1,
                                                {timestamp_column(unit, {value})});
      REQUIRE_THROWS_WITH(fft::batch_from_arrow(*far),
                          ContainsSubstring("column 'far' holds") && ContainsSubstring("outside the range"));
    }
    const auto edge = arrow::RecordBatch::Make(arrow::schema({arrow::field("edge", arrow::timestamp(unit))}), 2,
                                               {timestamp_column(unit, {kMax / scale, -(kMax / scale)})});
    REQUIRE(int64_values(*fft::batch_from_arrow(*edge).cols[0]) ==
            std::vector<std::optional<int64_t>>{kMax / scale * scale, -(kMax / scale) * scale});
  }
}

TEST_CASE("a nested column's tag names its type and not the dictionaries its strings were read as") {
  // Whether a string comes as a dictionary follows from how its file stored
  // it, so the same column has both forms across files and one tag.
  const auto words = arrow::dictionary(arrow::int32(), arrow::utf8());
  const auto element = [](const std::shared_ptr<arrow::DataType>& type) { return arrow::field("element", type); };
  struct Case {
    std::shared_ptr<arrow::DataType> stored, plain;
    std::string tag;
  };
  const std::vector<Case> cases{
      {arrow::list(element(words)), arrow::list(element(arrow::utf8())), "list<element: string>"},
      {arrow::large_list(element(words)), arrow::large_list(element(arrow::utf8())), "large_list<element: string>"},
      {arrow::struct_({arrow::field("name", words), arrow::field("n", arrow::int64())}),
       arrow::struct_({arrow::field("name", arrow::utf8()), arrow::field("n", arrow::int64())}),
       "struct<name: string, n: int64>"},
      {arrow::list(element(arrow::struct_({arrow::field("tags", arrow::list(element(words)))}))),
       arrow::list(element(arrow::struct_({arrow::field("tags", arrow::list(element(arrow::utf8())))}))),
       "list<element: struct<tags: list<element: string>>>"},
      {arrow::map(arrow::utf8(), words), arrow::map(arrow::utf8(), arrow::utf8()), "map<string, string>"},
      {arrow::struct_({arrow::field("v", arrow::fixed_size_list(element(words), 2))}),
       arrow::struct_({arrow::field("v", arrow::fixed_size_list(element(arrow::utf8()), 2))}),
       "struct<v: fixed_size_list<element: string>[2]>"},
      // The dictionary read gives a dictionary of string for a stored
      // large_string or string_view too, and delta pages give the stored type.
      {arrow::list(element(words)), arrow::list(element(arrow::large_utf8())), "list<element: string>"},
      {arrow::list(element(words)), arrow::list(element(arrow::utf8_view())), "list<element: string>"},
      {arrow::large_list(element(words)), arrow::large_list(element(arrow::utf8_view())),
       "large_list<element: string>"},
      {arrow::struct_({arrow::field("name", words)}), arrow::struct_({arrow::field("name", arrow::large_utf8())}),
       "struct<name: string>"},
      {arrow::map(arrow::utf8(), words), arrow::map(arrow::large_utf8(), arrow::utf8_view()), "map<string, string>"},
  };
  for (const Case& c : cases) {
    CAPTURE(c.tag);
    const auto stored = fft::schema_from_arrow(*arrow::schema({arrow::field("c", c.stored)}), "test");
    const auto plain = fft::schema_from_arrow(*arrow::schema({arrow::field("c", c.plain)}), "test");
    REQUIRE(stored.cols == fft::Schema{{{"c", c.tag}}}.cols);
    REQUIRE(plain.cols == stored.cols);
  }
  // Types that differ still have different tags: a list of numbers, a large
  // list, another field name.
  const auto tag = [](const std::shared_ptr<arrow::DataType>& type) {
    return fft::schema_from_arrow(*arrow::schema({arrow::field("c", type)}), "test").cols.front().second;
  };
  REQUIRE(tag(arrow::list(element(arrow::int64()))) == "list<element: int64>");
  REQUIRE(tag(arrow::large_list(element(words))) != tag(arrow::list(element(words))));
  REQUIRE(tag(arrow::large_list(element(arrow::large_utf8()))) != tag(arrow::list(element(arrow::large_utf8()))));
  REQUIRE(tag(arrow::list(arrow::field("item", words))) == "list<item: string>");
  // Whether a list's elements may be null is left out at every depth, and
  // whether a struct's field may be is not.
  const auto required = [](const std::string& name, const std::shared_ptr<arrow::DataType>& type) {
    return arrow::field(name, type, false);
  };
  const auto numbers = arrow::list(required("element", arrow::float32()));
  REQUIRE(tag(numbers) == "list<element: float>");
  REQUIRE(tag(arrow::large_list(required("element", numbers))) == "large_list<element: list<element: float>>");
  REQUIRE(tag(arrow::struct_({required("a", numbers)})) == "struct<a: list<element: float> not null>");
  REQUIRE(tag(arrow::map(arrow::utf8(), numbers)) == "map<string, list<element: float>>");
  // A column that is a dictionary itself, and a vector of them, were already
  // named by their values; a column of strings of any layout is utf8.
  REQUIRE(tag(words) == "utf8");
  REQUIRE(tag(arrow::fixed_size_list(element(words), 3)) == "utf8[3]");
  REQUIRE(tag(arrow::large_utf8()) == "utf8");
  REQUIRE(tag(arrow::utf8_view()) == "utf8");
  REQUIRE(tag(arrow::fixed_size_list(element(arrow::utf8_view()), 3)) == "utf8[3]");
}

namespace {

// A column of the strings a Builder makes (StringViewBuilder,
// LargeStringBuilder, or BinaryBuilder for bytes); nullopt is a null.
template <typename Builder>
std::shared_ptr<arrow::Array> strings_of(const std::vector<std::optional<std::string>>& values) {
  Builder builder;
  for (const auto& value : values) REQUIRE((value ? builder.Append(*value) : builder.AppendNull()).ok());
  std::shared_ptr<arrow::Array> out;
  REQUIRE(builder.Finish(&out).ok());
  return out;
}

std::vector<std::optional<std::string>> large_string_values(const arrow::Array& column) {
  REQUIRE(column.type_id() == arrow::Type::LARGE_STRING);
  const auto& strings = static_cast<const arrow::LargeStringArray&>(column);
  std::vector<std::optional<std::string>> out;
  for (int64_t row = 0; row < strings.length(); ++row) {
    out.push_back(strings.IsNull(row) ? std::nullopt : std::optional<std::string>(strings.GetString(row)));
  }
  return out;
}

enum class Pages { kDictionary, kPlain, kDelta };

// `tables` as the row groups of one Parquet file that stores its Arrow
// schema, as pyarrow does, so the reader gives back large_string and
// string_view. Every string leaf is in dictionary pages, in plain pages, or,
// for the leaves `delta` names, in DELTA_BYTE_ARRAY pages.
std::string string_pages_file(const TempDir& dir, const std::string& name,
                              const std::vector<std::shared_ptr<arrow::Table>>& tables, Pages pages,
                              const std::vector<std::string>& delta = {}) {
  parquet::WriterProperties::Builder properties;
  if (pages != Pages::kDictionary) properties.disable_dictionary();
  if (pages == Pages::kDelta) {
    for (const std::string& leaf : delta) properties.encoding(leaf, parquet::Encoding::DELTA_BYTE_ARRAY);
  }
  const std::string path = (dir.path / (name + ".parquet")).string();
  auto output = arrow::io::FileOutputStream::Open(path);
  REQUIRE(output.ok());
  auto writer = parquet::arrow::FileWriter::Open(*tables.front()->schema(), arrow::default_memory_pool(), *output,
                                                 properties.build(),
                                                 parquet::ArrowWriterProperties::Builder().store_schema()->build());
  REQUIRE(writer.ok());
  for (const auto& table : tables) REQUIRE((*writer)->WriteTable(*table, 1024).ok());
  REQUIRE((*writer)->Close().ok());
  REQUIRE((*output)->Close().ok());
  return path;
}

// The column a one-column batch of `column` enters the engine as.
std::shared_ptr<arrow::Array> entered(const std::shared_ptr<arrow::Array>& column) {
  return fft::batch_from_arrow(
             *arrow::RecordBatch::Make(arrow::schema({arrow::field("v", column->type())}), column->length(), {column}))
      .cols[0];
}

// `got` holds the buffers of `want`, a large_string column a builder made:
// the same validity bitmap (none without a null), offsets and bytes, byte for
// byte and of the same sizes, and the same null count.
void require_same_bits(const arrow::Array& got, const arrow::Array& want) {
  REQUIRE(want.type_id() == arrow::Type::LARGE_STRING);
  REQUIRE(got.type_id() == arrow::Type::LARGE_STRING);
  REQUIRE(got.ValidateFull().ok());
  REQUIRE(got.length() == want.length());
  REQUIRE(got.offset() == 0);
  REQUIRE(want.offset() == 0);
  REQUIRE(got.null_count() == want.null_count());
  const auto bytes_of = [](const std::shared_ptr<arrow::Buffer>& buffer) {
    return buffer ? std::optional<std::string>(buffer->ToString()) : std::nullopt;
  };
  REQUIRE(got.data()->buffers.size() == 3);
  for (std::size_t buffer = 0; buffer < 3; ++buffer) {
    CAPTURE(buffer);
    REQUIRE(bytes_of(got.data()->buffers[buffer]) == bytes_of(want.data()->buffers[buffer]));
  }
}

// A string_view column made by hand from its views, the data buffers they
// name, and whether each row holds a value.
std::shared_ptr<arrow::Array> views_column(const std::vector<arrow::BinaryViewType::c_type>& views,
                                           const std::vector<std::string>& data, const std::vector<bool>& valid) {
  REQUIRE(valid.size() == views.size());
  const auto rows = static_cast<int64_t>(views.size());
  auto bitmap = arrow::AllocateEmptyBitmap(rows);
  REQUIRE(bitmap.ok());
  int64_t nulls = 0;
  for (int64_t row = 0; row < rows; ++row) {
    if (valid[static_cast<std::size_t>(row)]) {
      arrow::bit_util::SetBit((*bitmap)->mutable_data(), row);
    } else {
      ++nulls;
    }
  }
  auto stored = arrow::AllocateBuffer(rows * static_cast<int64_t>(sizeof(arrow::BinaryViewType::c_type)));
  REQUIRE(stored.ok());
  std::copy(views.begin(), views.end(), reinterpret_cast<arrow::BinaryViewType::c_type*>((*stored)->mutable_data()));
  arrow::BufferVector buffers{*bitmap, std::move(*stored)};
  for (const std::string& bytes : data) buffers.push_back(arrow::Buffer::FromString(bytes));
  return arrow::MakeArray(arrow::ArrayData::Make(arrow::utf8_view(), rows, std::move(buffers), nulls));
}

}  // namespace

TEST_CASE("a string_view column enters the engine as large_string, and any other column as it came") {
  // Strings of up to 12 bytes sit inside their view; longer ones in a buffer.
  const std::vector<std::optional<std::string>> words{"a", std::nullopt, "", "a string of more than 12 bytes", "b"};
  const auto views = strings_of<arrow::StringViewBuilder>(words);
  const auto strings = utf8_column(words);
  const auto large = strings_of<arrow::LargeStringBuilder>(words);
  const auto input =
      arrow::RecordBatch::Make(arrow::schema({arrow::field("v", views->type()), arrow::field("s", strings->type()),
                                              arrow::field("l", large->type())}),
                               5, {views, strings, large});
  const fft::Batch batch = fft::batch_from_arrow(*input);
  REQUIRE(large_string_values(*batch.cols[0]) == words);
  REQUIRE(batch.cols[1] == input->column(1));
  REQUIRE(batch.cols[2] == input->column(2));
  REQUIRE(large_string_values(*fft::batch_from_arrow(*input->Slice(1, 3)).cols[0]) ==
          std::vector<std::optional<std::string>>(words.begin() + 1, words.begin() + 4));
}

TEST_CASE("a string_view column enters as the bits of the large_string a builder makes of its values") {
  using arrow::util::ToInlineBinaryView;
  // Three data buffers. A view of up to 12 bytes holds them itself; a longer
  // one names a buffer and an offset, in any order, and two name the same
  // bytes. A null row's view is never read: one names a buffer that does not
  // exist, one holds 2 bytes, one is zeros.
  const std::vector<std::string> data{"0123456789abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                                      "a string in the third buffer"};
  const auto at = [&](int32_t buffer, int32_t offset, int32_t size) {
    return arrow::util::ToNonInlineBinaryView(data[static_cast<std::size_t>(buffer)].data() + offset, size, buffer,
                                              offset);
  };
  arrow::BinaryViewType::c_type nowhere{};
  nowhere.ref = {1000, {}, 9, 1 << 30};
  const std::vector<arrow::BinaryViewType::c_type> views{ToInlineBinaryView(""),
                                                         ToInlineBinaryView("a"),
                                                         ToInlineBinaryView("twelve bytes"),
                                                         at(2, 2, 13),
                                                         nowhere,
                                                         at(0, 10, 16),
                                                         ToInlineBinaryView("zz"),
                                                         at(1, 0, 26),
                                                         at(0, 10, 16),
                                                         ToInlineBinaryView("b"),
                                                         arrow::BinaryViewType::c_type{},
                                                         at(2, 0, 28)};
  const std::vector<bool> valid{true, true, true, true, false, true, false, true, true, true, false, true};
  const std::vector<std::optional<std::string>> values{"",
                                                       "a",
                                                       "twelve bytes",
                                                       "string in the",
                                                       std::nullopt,
                                                       "abcdefghijklmnop",
                                                       std::nullopt,
                                                       "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                                                       "abcdefghijklmnop",
                                                       "b",
                                                       std::nullopt,
                                                       "a string in the third buffer"};
  const auto column = views_column(views, data, valid);
  REQUIRE(column->null_count() == 3);
  require_same_bits(*entered(column), *strings_of<arrow::LargeStringBuilder>(values));
  // Every slice: ones that start inside a byte of the bitmap, ones of nulls
  // only, ones without a null (whose result has no bitmap), and empty ones.
  for (int64_t offset = 0; offset <= 12; ++offset) {
    for (int64_t length = 0; offset + length <= 12; ++length) {
      CAPTURE(offset, length);
      const std::vector<std::optional<std::string>> rows(values.begin() + offset, values.begin() + offset + length);
      require_same_bits(*entered(column->Slice(offset, length)), *strings_of<arrow::LargeStringBuilder>(rows));
    }
  }
  // A column of nulls only takes no bytes, whatever its views say.
  const auto nulls =
      views_column(std::vector<arrow::BinaryViewType::c_type>(20, nowhere), data, std::vector<bool>(20, false));
  require_same_bits(*entered(nulls),
                    *strings_of<arrow::LargeStringBuilder>(std::vector<std::optional<std::string>>(20)));
}

TEST_CASE("random string_view columns enter as the bits of the large_string a builder makes of their values") {
  // 300 columns from a fixed generator: up to 69 rows of up to 40 letters,
  // nulls in no row, about one in four, about nine in ten, or every row, and
  // up to 9 rows sliced off the front. The builder keeps the bytes that do not
  // fit a view in data buffers of 64 bytes, so a column of more than 64 such
  // bytes names several. Then every null row's view is overwritten with one
  // of up to 1,000 bytes that names, past 12 bytes, a buffer that does not
  // exist.
  uint64_t state = 31;
  const auto draw = [&](uint64_t below) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (state >> 33) % below;
  };
  int several_buffers = 0;
  int null_only = 0;
  int without_nulls = 0;
  for (int round = 0; round < 300; ++round) {
    CAPTURE(round);
    const auto rows = static_cast<int64_t>(draw(70));
    const uint64_t share = draw(4);
    std::vector<std::optional<std::string>> values;
    arrow::StringViewBuilder builder;
    builder.SetBlockSize(64);
    for (int64_t row = 0; row < rows; ++row) {
      const bool null = share == 3 || (share == 1 && draw(4) == 0) || (share == 2 && draw(10) != 0);
      if (null) {
        values.emplace_back();
        REQUIRE(builder.AppendNull().ok());
      } else {
        std::string value;
        for (uint64_t byte = draw(41); byte > 0; --byte) value.push_back(static_cast<char>('a' + draw(26)));
        REQUIRE(builder.Append(value).ok());
        values.emplace_back(std::move(value));
      }
    }
    std::shared_ptr<arrow::Array> built;
    REQUIRE(builder.Finish(&built).ok());
    std::shared_ptr<arrow::ArrayData> scribbled = built->data()->Copy();
    auto views = arrow::AllocateBuffer(rows * static_cast<int64_t>(sizeof(arrow::BinaryViewType::c_type)));
    REQUIRE(views.ok());
    auto* view = reinterpret_cast<arrow::BinaryViewType::c_type*>((*views)->mutable_data());
    std::copy_n(built->data()->GetValues<arrow::BinaryViewType::c_type>(1), rows, view);
    for (int64_t row = 0; row < rows; ++row) {
      if (built->IsValid(row)) continue;
      view[row].ref = {static_cast<int32_t>(draw(1001)),
                       {},
                       1000 + static_cast<int32_t>(draw(9)),
                       static_cast<int32_t>(draw(uint64_t{1} << 20))};
    }
    scribbled->buffers[1] = std::move(*views);
    const auto offset = static_cast<int64_t>(draw(static_cast<uint64_t>(std::min<int64_t>(rows, 9)) + 1));
    const auto column = arrow::MakeArray(scribbled)->Slice(offset);
    const std::vector<std::optional<std::string>> kept(values.begin() + offset, values.end());
    require_same_bits(*entered(column), *strings_of<arrow::LargeStringBuilder>(kept));
    if (scribbled->buffers.size() > 3) ++several_buffers;
    if (column->length() > 0 && column->null_count() == column->length()) ++null_only;
    if (column->length() > 0 && column->null_count() == 0) ++without_nulls;
  }
  INFO(several_buffers << " columns name several data buffers, " << null_only << " hold only nulls, " << without_nulls
                       << " hold no null");
  REQUIRE(several_buffers > 100);
  REQUIRE(null_only > 30);
  REQUIRE(without_nulls > 30);
}

TEST_CASE("files that store strings of any layout in dictionary, plain or delta pages are read together") {
  TempDir dir;
  // A top-level string_view column, and large_string and string_view leaves
  // in a list, a large list, a struct and a fixed-size list.
  const std::vector<std::optional<std::string>> words{"a", std::nullopt, "a string of more than 12 bytes"};
  const auto offsets = numeric_column<arrow::Int32Type>({0, 2, 2, 3});
  const auto large_offsets = numeric_column<arrow::Int64Type>({0, 2, 2, 3});
  const auto large = strings_of<arrow::LargeStringBuilder>(words);
  const auto views = strings_of<arrow::StringViewBuilder>(words);
  const arrow::ArrayVector columns{views,
                                   *arrow::ListArray::FromArrays(*offsets, *large),
                                   *arrow::ListArray::FromArrays(*offsets, *views),
                                   *arrow::LargeListArray::FromArrays(*large_offsets, *views),
                                   *arrow::StructArray::Make({large, views}, std::vector<std::string>{"l", "v"}),
                                   *arrow::FixedSizeListArray::FromArrays(views, 1)};
  const auto schema =
      arrow::schema({arrow::field("word", views->type()), arrow::field("tags", columns[1]->type()),
                     arrow::field("seen", columns[2]->type()), arrow::field("big", columns[3]->type()),
                     arrow::field("pair", columns[4]->type()), arrow::field("one", columns[5]->type())});
  const auto table = arrow::Table::Make(schema, columns, 3);
  const auto empty = *arrow::Table::MakeEmpty(schema);
  const std::vector<std::string> leaves{
      "word", "tags.list.element", "seen.list.element", "big.list.element", "pair.l", "pair.v", "one.list.element"};
  // The delta file ends with an empty row group, which enters the engine as
  // an empty batch.
  const std::vector<std::string> files{string_pages_file(dir, "dictionary", {table}, Pages::kDictionary),
                                       string_pages_file(dir, "plain", {table}, Pages::kPlain),
                                       string_pages_file(dir, "delta", {table, empty}, Pages::kDelta, leaves)};
  {
    const std::unique_ptr<parquet::ParquetFileReader> stored = parquet::ParquetFileReader::OpenFile(files[2]);
    const std::unique_ptr<parquet::RowGroupMetaData> group = stored->metadata()->RowGroup(0);
    for (int leaf = 0; leaf < group->num_columns(); ++leaf) {
      const std::vector<parquet::Encoding::type> encodings = group->ColumnChunk(leaf)->encodings();
      REQUIRE(std::find(encodings.begin(), encodings.end(), parquet::Encoding::DELTA_BYTE_ARRAY) != encodings.end());
    }
  }
  const fft::Schema expected{{{"word", "utf8"},
                              {"tags", "list<element: string>"},
                              {"seen", "list<element: string>"},
                              {"big", "large_list<element: string>"},
                              {"pair", "struct<l: string, v: string>"},
                              {"one", "utf8[1]"}}};
  for (const std::string& first : files) {
    for (const std::string& second : files) {
      CAPTURE(first, second);
      REQUIRE(fft::open_source({first, second})->schema().cols == expected.cols);
    }
  }
  // The top-level column comes from the delta file as large_string, an empty
  // row group's too, and from the dictionary file as a dictionary of string.
  const auto delta = fft::open_source({files[2]});
  REQUIRE(delta->plan_tasks().size() == 2);
  REQUIRE(large_string_values(*read_task(*delta, 0).cols[0]) == words);
  const fft::Batch none = read_task(*delta, 1);
  REQUIRE(none.rows == 0);
  REQUIRE(none.cols[0]->type_id() == arrow::Type::LARGE_STRING);
  const fft::Batch dictionary = read_task(*fft::open_source({files[0]}), 0);
  REQUIRE(dictionary.cols[0]->type()->Equals(arrow::dictionary(arrow::int32(), arrow::utf8())));

  // Columns that differ in type are still refused, named by their tags.
  const auto one_column = [&](const std::string& name, const std::string& column,
                              const std::shared_ptr<arrow::Array>& values, Pages pages) {
    const auto alone = arrow::Table::Make(arrow::schema({arrow::field(column, values->type())}), {values});
    return string_pages_file(dir, name, {alone}, pages, {column, column + ".list.element"});
  };
  const std::string word_views = one_column("word_views", "word", views, Pages::kDelta);
  const std::string word_numbers =
      one_column("word_numbers", "word", numeric_column<arrow::Int64Type>({1, 2, 3}), Pages::kPlain);
  REQUIRE_THROWS_WITH(fft::open_source({word_views, word_numbers}),
                      EndsWith("word_numbers.parquet: column 'word' is i64 but " + word_views + " has utf8"));
  const std::string tags_large = one_column("tags_large", "tags", columns[1], Pages::kDelta);
  const std::string tags_numbers =
      one_column("tags_numbers", "tags",
                 *arrow::ListArray::FromArrays(*offsets, *numeric_column<arrow::Int64Type>({1, 2, 3})), Pages::kPlain);
  REQUIRE_THROWS_WITH(
      fft::open_source({tags_large, tags_numbers}),
      EndsWith("column 'tags' is list<element: int64> but " + tags_large + " has list<element: string>"));
  const std::string tags_big = one_column("tags_big", "tags", columns[3], Pages::kDelta);
  REQUIRE_THROWS_WITH(
      fft::open_source({tags_large, tags_big}),
      EndsWith("column 'tags' is large_list<element: string> but " + tags_large + " has list<element: string>"));
  // Strings and bytes stay two types, at the top level and inside a list.
  const auto blobs = strings_of<arrow::BinaryBuilder>(words);
  const std::string word_blobs = one_column("word_blobs", "word", blobs, Pages::kPlain);
  REQUIRE_THROWS_WITH(fft::open_source({word_views, word_blobs}),
                      EndsWith("word_blobs.parquet: column 'word' is binary but " + word_views + " has utf8"));
  const std::string tags_blobs =
      one_column("tags_blobs", "tags", *arrow::ListArray::FromArrays(*offsets, *blobs), Pages::kPlain);
  REQUIRE_THROWS_WITH(
      fft::open_source({tags_large, tags_blobs}),
      EndsWith("column 'tags' is list<element: binary> but " + tags_large + " has list<element: string>"));
}

TEST_CASE("files must agree on whether a column holds integers, naive timestamps or zoned ones") {
  using arrow::TimeUnit;
  using fft::testing::timestamp_column;
  TempDir dir;
  const auto write = [&](const std::string& name, const std::shared_ptr<arrow::Array>& column) {
    const auto table = arrow::Table::Make(arrow::schema({arrow::field("t", column->type())}), {column});
    const std::string path = (dir.path / name).string();
    auto output = arrow::io::FileOutputStream::Open(path);
    REQUIRE(output.ok());
    REQUIRE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *output, 1024).ok());
    REQUIRE((*output)->Close().ok());
    return path;
  };
  const std::string epochs = write("epochs.parquet", numeric_column<arrow::Int64Type>({1'700'000'000}));
  const std::string seconds = write("seconds.parquet", timestamp_column(TimeUnit::SECOND, {1'700'000'000}));
  const std::string micros = write("micros.parquet", timestamp_column(TimeUnit::MICRO, {5}));
  const std::string utc = write("utc.parquet", timestamp_column(TimeUnit::MICRO, {5}, "UTC"));
  const std::string york = write("york.parquet", timestamp_column(TimeUnit::MILLI, {5}, "America/New_York"));
  REQUIRE_THROWS_WITH(fft::open_source({epochs, seconds}),
                      ContainsSubstring("column 't' is a timestamp without a time zone but") &&
                          ContainsSubstring("epochs.parquet has i64"));
  REQUIRE_THROWS_WITH(fft::open_source({micros, utc}), ContainsSubstring("is a timestamp with a time zone but") &&
                                                           ContainsSubstring("has a timestamp without a time zone"));
  // The unit and the zone may differ: each unit rescales to microseconds, and
  // a zoned column holds UTC instants whatever its zone.
  REQUIRE(fft::open_source({seconds, micros})->schema().cols == fft::Schema{{{"t", "i64"}}}.cols);
  REQUIRE(fft::open_source({utc, york})->schema().cols == fft::Schema{{{"t", "i64"}}}.cols);
}

TEST_CASE("Parquet timestamp columns read as int64 microseconds") {
  using arrow::TimeUnit;
  using fft::testing::timestamp_column;
  TempDir dir;
  const auto table = arrow::Table::Make(arrow::schema({arrow::field("ms", arrow::timestamp(TimeUnit::MILLI)),
                                                       arrow::field("ns", arrow::timestamp(TimeUnit::NANO, "UTC"))}),
                                        {timestamp_column(TimeUnit::MILLI, {2, std::nullopt, -3}),
                                         timestamp_column(TimeUnit::NANO, {999, -999, 1'000}, "UTC")});
  const std::string path = (dir.path / "stamps.parquet").string();
  {
    auto output = arrow::io::FileOutputStream::Open(path);
    REQUIRE(output.ok());
    const arrow::Status written = parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *output, 1024);
    INFO(written.ToString());
    REQUIRE(written.ok());
    REQUIRE((*output)->Close().ok());
  }
  auto source = fft::open_source({path});
  REQUIRE(source->schema().cols == fft::Schema{{{"ms", "i64"}, {"ns", "i64"}}}.cols);
  const std::vector<std::optional<int64_t>> ms{2'000, std::nullopt, -3'000};
  const std::vector<std::optional<int64_t>> ns{0, -1, 1};
  auto readers = source->readers(1, nullptr);
  std::vector<std::optional<int64_t>> streamed_ms;
  std::vector<std::optional<int64_t>> streamed_ns;
  readers[0]->read_batches(source->plan_tasks()[0], 2, [&](fft::Batch batch) {
    for (const auto& value : int64_values(*batch.cols[0])) streamed_ms.push_back(value);
    for (const auto& value : int64_values(*batch.cols[1])) streamed_ns.push_back(value);
  });
  REQUIRE(streamed_ms == ms);
  REQUIRE(streamed_ns == ns);

  // An empty row group reads back as an empty int64 column too.
  fft::write_part(dir.path.string(), 0, make_batch({"t"}, {timestamp_column(TimeUnit::MICRO, {})}));
  auto empty = fft::open_source({part(dir, 0)});
  unsigned calls = 0;
  empty->readers(1, nullptr)[0]->read_batches(empty->plan_tasks()[0], 2, [&](fft::Batch batch) {
    REQUIRE(batch.cols[0]->type_id() == arrow::Type::INT64);
    ++calls;
  });
  REQUIRE(calls == 1);
}

TEST_CASE("dictionary indices outside their dictionary are refused") {
  TempDir dir;
  const std::string clean = dictionary_file(dir, "clean", "");
  auto source = fft::open_source({clean});
  const fft::Batch read = read_task(*source, 0);
  REQUIRE(read.cols[0]->type_id() == arrow::Type::DICTIONARY);
  const auto& column = static_cast<const arrow::DictionaryArray&>(*read.cols[0]);
  REQUIRE(column.dictionary()->length() == 3);
  REQUIRE(column.GetValueIndex(95) == 2);
  // From row 16 on, index 3 (one past the end) at bit width 2, or 0xffffffff
  // (-1 as int32) at bit width 32: a run of 16 zeros, then a run of 80. In
  // "short", index 3 fills rows 16 to 31, and then comes a run of 1,016
  // values that the page cannot hold. The chunk holds no plain page, so only
  // Arrow's decoder reads its page of indices, and the check of each batch
  // refuses rows 16 to 23, before the decoder runs out in "short".
  const std::vector<std::pair<std::string, std::string>> corrupt{
      {"past", std::string("\x02\x20\x00\xa0\x01\x03", 6)},
      {"negative", std::string("\x20\x20\x00\x00\x00\x00\xa0\x01\xff\xff\xff\xff", 12)},
      {"short", std::string("\x02\x20\x00\x20\x03\xff\x01", 7)}};
  for (const auto& [name, runs] : corrupt) {
    CAPTURE(name);
    const std::string path = dictionary_file(dir, name, runs);
    auto corrupt_source = fft::open_source({path});
    const fft::Task task = corrupt_source->plan_tasks()[0];
    const std::string message = path + ": failed to read row group 0: column 'c' has a dictionary index outside";
    auto readers = corrupt_source->readers(1, nullptr);
    std::size_t batches = 0;
    REQUIRE_THROWS_WITH(readers[0]->read_batches(task, 8, [&](fft::Batch) { ++batches; }), ContainsSubstring(message));
    REQUIRE(batches == 2);  // rows 0 to 15 are whole, row 16 is not
  }
}

TEST_CASE("dictionary indices outside a dictionary inside a list, struct or map are refused") {
  TempDir dir;
  // 195 strings that use all 13 entries, every seventh one null, and the
  // same strings without nulls for a map's keys.
  std::vector<std::string> entries{"aa", "bb"};
  for (int i = 0; i < 10; ++i) entries.push_back("c" + std::to_string(i));
  entries.emplace_back("zz");
  std::vector<std::optional<std::string>> words;
  std::vector<std::optional<std::string>> strings;
  for (std::size_t i = 0; i < 195; ++i) {
    words.emplace_back(entries[i % 13]);
    strings.push_back(i % 7 == 3 ? std::nullopt : words.back());
  }
  const std::shared_ptr<arrow::Array> values = utf8_column(strings);
  // A column whose nulls give the validity of `rows` rows, every `every`th
  // one null.
  const auto nulls = [](int64_t rows, int64_t every) {
    std::vector<std::optional<int8_t>> slots;
    for (int64_t row = 0; row < rows; ++row) {
      slots.push_back(row % every == every / 2 ? std::nullopt : std::optional<int8_t>(0));
    }
    return numeric_column<arrow::Int8Type>(slots);
  };
  const std::shared_ptr<arrow::Array> lists = nulls(65, 5);
  const std::shared_ptr<arrow::Array> records = nulls(195, 11);
  std::vector<std::optional<int32_t>> offsets;
  std::vector<std::optional<int64_t>> large_offsets;
  for (int32_t offset = 0; offset <= 195; offset += 3) {
    offsets.emplace_back(offset);
    large_offsets.emplace_back(offset);
  }
  const auto offsets32 = numeric_column<arrow::Int32Type>(offsets);
  const auto offsets64 = numeric_column<arrow::Int64Type>(large_offsets);
  std::vector<std::optional<int64_t>> numbers;
  for (int64_t i = 0; i < 195; ++i) numbers.emplace_back(i);
  const auto pool = arrow::default_memory_pool();
  const std::shared_ptr<arrow::Array> map =
      arrow::MapArray::FromArrays(offsets32, utf8_column(words), values, pool).ValueOrDie();
  const std::shared_ptr<arrow::Array> structs =
      arrow::StructArray::Make({values, numeric_column<arrow::Int64Type>(numbers)},
                               std::vector<std::string>{"name", "n"}, records->null_bitmap(), records->null_count())
          .ValueOrDie();

  struct Case {
    std::string name;
    std::shared_ptr<arrow::Array> column;
    int leaf;
    arrow::Type::type read_as;  // the type the reader gives the strings
    std::string problem;
  };
  const std::string outside = "column 'c' has a dictionary index outside its dictionary: Index 12 out of bounds";
  // Strings at any depth inside a fixed-size list are read plain: Arrow's
  // decoder refuses the index, and the column that fails on its own is named.
  const std::string plain = "column 'c' cannot be decoded: Invalid: Index not in dictionary bounds";
  const std::vector<Case> cases{
      {"list",
       arrow::ListArray::FromArrays(*offsets32, *values, pool, lists->null_bitmap(), lists->null_count()).ValueOrDie(),
       0, arrow::Type::DICTIONARY, outside},
      {"large_list",
       arrow::LargeListArray::FromArrays(*offsets64, *values, pool, lists->null_bitmap(), lists->null_count())
           .ValueOrDie(),
       0, arrow::Type::DICTIONARY, outside},
      {"fixed_size_list",
       arrow::FixedSizeListArray::FromArrays(values, 3, lists->null_bitmap(), lists->null_count()).ValueOrDie(), 0,
       arrow::Type::STRING, plain},
      {"struct", structs, 0, arrow::Type::DICTIONARY, outside},
      {"map keys", map, 0, arrow::Type::DICTIONARY, outside},
      {"map values", map, 1, arrow::Type::DICTIONARY, outside},
      {"list of structs",
       arrow::ListArray::FromArrays(*offsets32, *structs, pool, lists->null_bitmap(), lists->null_count()).ValueOrDie(),
       0, arrow::Type::DICTIONARY, outside},
      {"fixed_size_list of structs",
       arrow::FixedSizeListArray::FromArrays(structs, 3, lists->null_bitmap(), lists->null_count()).ValueOrDie(), 0,
       arrow::Type::STRING, plain},
  };
  for (const Case& c : cases) {
    CAPTURE(c.name);
    // A clean column before the damaged one, which the error does not name.
    std::vector<std::optional<int64_t>> counts;
    for (int64_t row = 0; row < c.column->length(); ++row) counts.emplace_back(row);
    const auto table =
        arrow::Table::Make(arrow::schema({arrow::field("before", arrow::int64()), arrow::field("c", c.column->type())}),
                           {numeric_column<arrow::Int64Type>(counts), c.column});
    const std::string clean = (dir.path / (c.name + ".parquet")).string();
    {
      auto output = arrow::io::FileOutputStream::Open(clean);
      REQUIRE(output.ok());
      parquet::WriterProperties::Builder properties;
      properties.compression(parquet::Compression::UNCOMPRESSED)->disable_statistics();
      // The stored Arrow schema brings back the large and fixed-size lists.
      const arrow::Status written =
          parquet::arrow::WriteTable(*table, pool, *output, 1024, properties.build(),
                                     parquet::ArrowWriterProperties::Builder().store_schema()->build());
      INFO(written.ToString());
      REQUIRE(written.ok());
      REQUIRE((*output)->Close().ok());
    }
    auto source = fft::open_source({clean});
    const fft::Batch read = read_task(*source, 0);
    REQUIRE(read.cols[1]->type_id() == c.column->type_id());
    REQUIRE(read.cols[1]->length() == c.column->length());
    const arrow::ArrayData* innermost = read.cols[1]->data().get();
    while (!innermost->child_data.empty()) innermost = innermost->child_data.front().get();
    REQUIRE(innermost->type->id() == c.read_as);

    const std::string damaged = (dir.path / (c.name + "-damaged.parquet")).string();
    drop_last_dictionary_entry(clean, c.leaf + 1, damaged);
    auto damaged_source = fft::open_source({damaged});
    auto readers = damaged_source->readers(1, nullptr);
    // Two rows a batch: the first rows use no damaged index, so the batches
    // that hold them arrive whole, and the failure comes in a later batch.
    std::size_t batches = 0;
    REQUIRE_THROWS_WITH(readers[0]->read_batches(damaged_source->plan_tasks()[0], 2, [&](fft::Batch) { ++batches; }),
                        damaged + ": failed to read row group 0: " + c.problem);
    REQUIRE(batches > 0);
    // With 'c' read alone, it is the first column read and the second in the
    // file: the error names it all the same.
    const std::vector<std::string> selected{"c"};
    auto projected = damaged_source->readers(1, &selected);
    REQUIRE_THROWS_WITH(projected[0]->read_batches(damaged_source->plan_tasks()[0], 2, [](fft::Batch) {}),
                        damaged + ": failed to read row group 0: " + c.problem);
  }
}

namespace {

// How a file for the dictionary page tests is laid out.
struct PageLayout {
  int64_t row_group_size;
  int64_t dictionary_limit;  // the dictionary page limit in bytes; 0 keeps the writer's
  bool data_page_v2;
  bool store_schema;
};

// Writes `table` to `path` with `compression`, without statistics and with a
// page index, laid out as `layout` says. A dictionary limit also makes the
// writer look at it every 50 values and end a data page near every
// `page_size` bytes. With `int96`, timestamps are stored as INT96. With
// `format_1_0`, the file is written in format 1.0, whose dictionary pages are
// PLAIN_DICTIONARY.
void write_pages(const std::string& path, const arrow::Table& table, const PageLayout& layout,
                 parquet::Compression::type compression = parquet::Compression::UNCOMPRESSED, bool int96 = false,
                 bool format_1_0 = false, int64_t page_size = 400) {
  parquet::WriterProperties::Builder properties;
  if (format_1_0) properties.version(parquet::ParquetVersion::PARQUET_1_0);
  properties.compression(compression)
      ->disable_statistics()
      ->set_size_statistics_level(parquet::SizeStatisticsLevel::None)
      ->enable_write_page_index();
  properties.data_page_version(layout.data_page_v2 ? parquet::ParquetDataPageVersion::V2
                                                   : parquet::ParquetDataPageVersion::V1);
  if (layout.dictionary_limit > 0) {
    properties.dictionary_pagesize_limit(layout.dictionary_limit)->write_batch_size(50)->data_pagesize(page_size);
  }
  parquet::ArrowWriterProperties::Builder arrow_properties;
  if (layout.store_schema) arrow_properties.store_schema();
  if (int96) arrow_properties.enable_deprecated_int96_timestamps();
  auto output = arrow::io::FileOutputStream::Open(path);
  REQUIRE(output.ok());
  const arrow::Status written =
      parquet::arrow::WriteTable(table, arrow::default_memory_pool(), *output, layout.row_group_size,
                                 properties.build(), arrow_properties.build());
  INFO(written.ToString());
  REQUIRE(written.ok());
  REQUIRE((*output)->Close().ok());
}

void write_contents(const std::string& path, const std::string& bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  REQUIRE(file.good());
}

// Overwrites the value `old` in the dictionary page of column chunk
// (`group`, `leaf`) of the file at `path` with `fresh`, of the same length,
// so that the page holds `fresh` twice. A value in a PLAIN page is its length
// in 4 little-endian bytes, then its bytes.
void repeat_dictionary_value(const std::string& path, int group, int leaf, const std::string& old,
                             const std::string& fresh) {
  REQUIRE(old.size() == fresh.size());
  std::size_t start = 0;
  std::size_t end = 0;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(group);
    const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(leaf);
    REQUIRE(chunk->has_dictionary_page());
    start = static_cast<std::size_t>(chunk->dictionary_page_offset());
    end = static_cast<std::size_t>(chunk->data_page_offset());
  }
  std::string bytes = file_contents(path);
  std::string value;
  for (int shift = 0; shift < 32; shift += 8) value.push_back(static_cast<char>((old.size() >> shift) & 0xffu));
  value += old;
  const std::size_t at = bytes.find(value, start);
  REQUIRE(at < end);
  REQUIRE(bytes.find(value, at + 1) >= end);
  bytes.replace(at + 4, fresh.size(), fresh);
  write_contents(path, bytes);
}

// Adds one to the length that the uncompressed dictionary page of column
// chunk (`group`, 0) of the file at `path` states for `last`, its last value,
// so that the value runs one byte past the page.
void lengthen_last_dictionary_value(const std::string& path, int group, const std::string& last) {
  std::size_t start = 0;
  std::size_t end = 0;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(group);
    const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(0);
    REQUIRE(chunk->has_dictionary_page());
    start = static_cast<std::size_t>(chunk->dictionary_page_offset());
    end = static_cast<std::size_t>(chunk->data_page_offset());
  }
  std::string bytes = file_contents(path);
  REQUIRE(last.size() < 255);
  const std::string value = std::string{static_cast<char>(last.size()), '\0', '\0', '\0'} + last;
  const std::size_t at = bytes.find(value, start);
  REQUIRE(at + value.size() == end);
  bytes[at] = static_cast<char>(last.size() + 1);
  write_contents(path, bytes);
}

// The count of values that the dictionary page of column chunk (`group`,
// `leaf`) of the file at `path` states.
int32_t dictionary_page_count(const std::string& path, int group, int leaf) {
  const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
  const std::shared_ptr<parquet::RowGroupReader> row_group = file->RowGroup(group);
  const std::unique_ptr<parquet::PageReader> pages = row_group->GetColumnPageReader(leaf);
  const std::shared_ptr<parquet::Page> page = pages->NextPage();
  REQUIRE(page != nullptr);
  REQUIRE(page->type() == parquet::PageType::DICTIONARY_PAGE);
  return static_cast<const parquet::DictionaryPage&>(*page).num_values();
}

// The data pages of column chunk (`group`, `leaf`) of the file at `path`, in
// order: whether each is plain (else it holds dictionary indices, which
// format 1.0 marks PLAIN_DICTIONARY).
std::vector<bool> plain_data_pages(const std::string& path, int group, int leaf) {
  std::vector<bool> plain;
  const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
  const std::shared_ptr<parquet::RowGroupReader> row_group = file->RowGroup(group);
  const std::unique_ptr<parquet::PageReader> pages = row_group->GetColumnPageReader(leaf);
  while (const std::shared_ptr<parquet::Page> page = pages->NextPage()) {
    if (page->type() == parquet::PageType::DATA_PAGE || page->type() == parquet::PageType::DATA_PAGE_V2) {
      const parquet::Encoding::type encoding = static_cast<const parquet::DataPage&>(*page).encoding();
      REQUIRE((encoding == parquet::Encoding::PLAIN || encoding == parquet::Encoding::RLE_DICTIONARY ||
               encoding == parquet::Encoding::PLAIN_DICTIONARY));
      plain.push_back(encoding == parquet::Encoding::PLAIN);
    }
  }
  return plain;
}

// The data pages of column chunk (`group`, `leaf`) of the file at `path`, in
// order: the values each states, and its bytes after its header as Arrow's
// page reader gives them, which in an uncompressed chunk are those of the file.
std::vector<std::pair<int32_t, std::string>> data_page_contents(const std::string& path, int group, int leaf) {
  std::vector<std::pair<int32_t, std::string>> contents;
  const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
  const std::shared_ptr<parquet::RowGroupReader> row_group = file->RowGroup(group);
  const std::unique_ptr<parquet::PageReader> pages = row_group->GetColumnPageReader(leaf);
  while (const std::shared_ptr<parquet::Page> page = pages->NextPage()) {
    if (page->type() == parquet::PageType::DATA_PAGE || page->type() == parquet::PageType::DATA_PAGE_V2) {
      const auto& data = static_cast<const parquet::DataPage&>(*page);
      contents.emplace_back(data.num_values(), std::string(reinterpret_cast<const char*>(data.data()),
                                                           static_cast<std::size_t>(data.size())));
    }
  }
  return contents;
}

// Rewrites the data pages of column chunk (0, `leaf`) of the file at `path`
// in `order`, which lists their positions in the chunk. Parquet allows any
// order of a chunk's data pages, though no writer here changes it.
void reorder_data_pages(const std::string& path, int leaf, const std::vector<std::size_t>& order) {
  std::vector<parquet::PageLocation> locations;
  std::size_t start = 0;
  std::size_t end = 0;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::shared_ptr<parquet::PageIndexReader> index = file->GetPageIndexReader();
    const std::shared_ptr<parquet::RowGroupPageIndexReader> group_index = index->RowGroup(0);
    const std::shared_ptr<parquet::OffsetIndex> offsets = group_index->GetOffsetIndex(leaf);
    locations = offsets->page_locations();
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(0);
    const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(leaf);
    start = static_cast<std::size_t>(chunk->dictionary_page_offset());
    end = start + static_cast<std::size_t>(chunk->total_compressed_size());
  }
  REQUIRE(order.size() == locations.size());
  const std::string bytes = file_contents(path);
  std::string pages = bytes.substr(start, static_cast<std::size_t>(locations.front().offset) - start);
  for (const std::size_t i : order) {
    pages += bytes.substr(static_cast<std::size_t>(locations.at(i).offset),
                          static_cast<std::size_t>(locations.at(i).compressed_page_size));
  }
  REQUIRE(pages.size() == end - start);
  write_contents(path, bytes.substr(0, start) + pages + bytes.substr(end));
}

// Moves the plain data pages of column chunk (0, `leaf`) of the file at
// `path` in front of its pages of dictionary indices, each kind in its own
// order.
void plain_pages_first(const std::string& path, int leaf) {
  const std::vector<bool> plain = plain_data_pages(path, 0, leaf);
  std::vector<std::size_t> order;
  for (const bool want : {true, false}) {
    for (std::size_t i = 0; i < plain.size(); ++i) {
      if (plain[i] == want) order.push_back(i);
    }
  }
  reorder_data_pages(path, leaf, order);
}

// Moves the last page of dictionary indices of column chunk (0, `leaf`) of
// the file at `path` behind its plain pages, and returns its position in the
// chunk before the move.
std::size_t last_page_of_indices_last(const std::string& path, int leaf) {
  const std::vector<bool> plain = plain_data_pages(path, 0, leaf);
  const auto last = static_cast<std::size_t>(std::find(plain.rbegin(), plain.rend(), false).base() - plain.begin()) - 1;
  REQUIRE(last < plain.size());
  std::vector<std::size_t> order;
  for (const bool want : {false, true}) {
    for (std::size_t i = 0; i < plain.size(); ++i) {
      if (plain[i] == want && i != last) order.push_back(i);
    }
  }
  order.push_back(last);
  reorder_data_pages(path, leaf, order);
  return last;
}

// The values of string leaf `leaf` of the file at `path`, nulls left out, as
// Parquet's own column reader reads them: it looks every index up in the
// dictionary page itself, repeat or not.
std::vector<std::string> page_values(const std::string& path, int leaf) {
  std::vector<std::string> out;
  const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
  for (int group = 0; group < file->metadata()->num_row_groups(); ++group) {
    const std::shared_ptr<parquet::RowGroupReader> row_group = file->RowGroup(group);
    const std::shared_ptr<parquet::ColumnReader> column = row_group->Column(leaf);
    auto* strings = dynamic_cast<parquet::ByteArrayReader*>(column.get());
    REQUIRE(strings != nullptr);
    std::vector<parquet::ByteArray> values(64);
    std::vector<int16_t> definitions(64);
    std::vector<int16_t> repetitions(64);
    while (strings->HasNext()) {
      int64_t read = 0;
      strings->ReadBatch(64, definitions.data(), repetitions.data(), values.data(), &read);
      for (int64_t i = 0; i < read; ++i) {
        const parquet::ByteArray& value = values[static_cast<std::size_t>(i)];
        out.emplace_back(reinterpret_cast<const char*>(value.ptr), value.len);
      }
    }
  }
  return out;
}

// Appends to `out` the values of column 'c' that the engine reads from every
// row group of the file at `path`, `batch_size` rows a batch, nulls left out
// and lists flattened. `batches` counts the batches of each row group.
void engine_values(const std::string& path, int64_t batch_size, const std::vector<std::string>* columns,
                   std::vector<std::string>& out, std::vector<std::size_t>& batches) {
  auto source = fft::open_source({path});
  auto readers = source->readers(1, columns);
  batches.assign(source->plan_tasks().size(), 0);
  for (std::size_t task = 0; task < batches.size(); ++task) {
    readers[0]->read_batches(source->plan_tasks()[task], batch_size, [&](fft::Batch batch) {
      ++batches[task];
      const auto name = std::find(batch.names.begin(), batch.names.end(), "c");
      REQUIRE(name != batch.names.end());
      std::shared_ptr<arrow::Array> strings = batch.cols[static_cast<std::size_t>(name - batch.names.begin())];
      if (strings->type_id() == arrow::Type::LIST) {
        strings = static_cast<const arrow::ListArray&>(*strings).Flatten().ValueOrDie();
      }
      REQUIRE(strings->type()->Equals(arrow::dictionary(arrow::int32(), arrow::utf8())));
      const auto& column = static_cast<const arrow::DictionaryArray&>(*strings);
      const auto& words = static_cast<const arrow::StringArray&>(*column.dictionary());
      for (int64_t row = 0; row < column.length(); ++row) {
        if (column.IsValid(row)) out.push_back(words.GetString(column.GetValueIndex(row)));
      }
    });
  }
}

// A dictionary column whose dictionary holds 13 values, "bb" second and "zz"
// last, with the row indices `indices`. The writer puts each of the 13 into
// the dictionary page, whether a row uses it or not.
std::shared_ptr<arrow::Array> thirteen_value_column(const std::vector<int32_t>& indices) {
  std::vector<std::optional<std::string>> values{"aa", "bb"};
  for (int i = 0; i < 10; ++i) values.emplace_back("c" + std::to_string(i));
  values.emplace_back("zz");
  const std::vector<std::optional<int32_t>> slots(indices.begin(), indices.end());
  return arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::utf8()),
                                            numeric_column<arrow::Int32Type>(slots), utf8_column(values))
      .ValueOrDie();
}

// `copies` runs of the indices 0 to `last`, 20 rows each.
std::vector<int32_t> runs_of_indices(int32_t last, int copies) {
  std::vector<int32_t> indices;
  for (int copy = 0; copy < copies; ++copy) {
    for (int32_t index = 0; index <= last; ++index) indices.insert(indices.end(), 20, index);
  }
  return indices;
}

// A column of `rows` strings, row `r` holding `value(r)`.
std::shared_ptr<arrow::Array> strings_column(int64_t rows, const std::function<std::string(int64_t)>& value) {
  std::vector<std::optional<std::string>> values;
  for (int64_t row = 0; row < rows; ++row) values.emplace_back(value(row));
  return utf8_column(values);
}

// Rewrites the count of entries that the dictionary page of column chunk
// (`group`, `leaf`) of the file at `path` declares to `count(declared)`, and
// returns the count it declared. The page's values stay as they are. In
// Thrift's compact encoding the dictionary page header (field 7 of the page
// header, a struct: 0x4c) opens with num_values (field 1, an i32: 0x15) as a
// zigzag varint; the new count must take as many bytes as the old one.
int32_t declare_dictionary_entries(const std::string& path, int group, int leaf,
                                   const std::function<int32_t(int32_t)>& count) {
  std::size_t start = 0;
  std::size_t end = 0;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(group);
    const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(leaf);
    REQUIRE(chunk->has_dictionary_page());
    start = static_cast<std::size_t>(chunk->dictionary_page_offset());
    end = static_cast<std::size_t>(chunk->data_page_offset());
  }
  std::string bytes = file_contents(path);
  const std::string field("\x4c\x15", 2);
  const std::size_t at = bytes.find(field, start);
  REQUIRE(at < end);
  REQUIRE(bytes.find(field, at + 1) >= end);
  uint32_t zigzag = 0;
  std::size_t length = 0;
  for (int shift = 0;; shift += 7) {
    const auto byte = static_cast<uint8_t>(bytes.at(at + 2 + length++));
    zigzag |= static_cast<uint32_t>(byte & 0x7fu) << shift;
    if ((byte & 0x80u) == 0) break;
  }
  const auto declared = static_cast<int32_t>(zigzag >> 1);
  std::string fresh;
  for (auto rest = static_cast<uint32_t>(count(declared)) << 1; fresh.empty() || rest != 0; rest >>= 7) {
    fresh.push_back(static_cast<char>((rest & 0x7fu) | (rest > 0x7fu ? 0x80u : 0u)));
  }
  REQUIRE(fresh.size() == length);
  bytes.replace(at + 2, length, fresh);
  write_contents(path, bytes);
  return declared;
}

// Appends to `out` the values of leaf `leaf` under `data`, a column of a
// batch, nulls left out. The leaves are the arrays without children, in the
// order Parquet numbers a column's leaves; `seen` counts those passed.
void leaf_values(const std::shared_ptr<arrow::ArrayData>& data, int leaf, int& seen, std::vector<std::string>& out) {
  if (!data->child_data.empty()) {
    for (const std::shared_ptr<arrow::ArrayData>& child : data->child_data) leaf_values(child, leaf, seen, out);
    return;
  }
  if (seen++ != leaf) return;
  REQUIRE(data->type->id() == arrow::Type::DICTIONARY);
  const auto column = std::static_pointer_cast<arrow::DictionaryArray>(arrow::MakeArray(data));
  REQUIRE(arrow::is_binary_like(column->dictionary()->type_id()));
  const auto& words = static_cast<const arrow::BinaryArray&>(*column->dictionary());
  for (int64_t row = 0; row < column->length(); ++row) {
    if (column->IsValid(row)) out.push_back(words.GetString(column->GetValueIndex(row)));
  }
}

}  // namespace

TEST_CASE("an index past the dictionary page is refused in a chunk that falls back to plain pages") {
  // Arrow's reader appends the values of the plain pages that follow a
  // dictionary page to the batch's dictionary. An index at or past the
  // page's count used to name such a value, without an error, whenever the
  // batch held it.
  TempDir dir;
  // 600 values, each its own. With a dictionary page limit of 300 bytes,
  // looked at every 50 values, the page holds the first 50 or so values,
  // pages of indices hold their rows, and plain pages hold the rest.
  const auto numbered = [](const std::string& prefix) {
    return [prefix](int64_t row) {
      const std::string digits = std::to_string(row);
      return prefix + std::string(4 - digits.size(), '0') + digits;
    };
  };
  const std::shared_ptr<arrow::Array> distinct = strings_column(600, numbered("u"));
  std::shared_ptr<arrow::ArrayData> bytes = distinct->data()->Copy();
  bytes->type = arrow::binary();
  // The same values with every seventh one null: a page then holds fewer
  // indices than levels.
  std::vector<std::optional<std::string>> words;
  for (int64_t row = 0; row < 600; ++row) {
    words.push_back(row % 7 == 3 ? std::nullopt : std::optional<std::string>(numbered("u")(row)));
  }
  const std::shared_ptr<arrow::Array> sparse = utf8_column(words);
  std::vector<std::optional<int32_t>> offsets;
  for (int32_t offset = 0; offset <= 600; offset += 3) offsets.emplace_back(offset);
  std::vector<std::optional<int64_t>> numbers;
  for (int64_t row = 0; row < 600; ++row) numbers.emplace_back(row);
  const auto offsets32 = numeric_column<arrow::Int32Type>(offsets);
  const auto pool = arrow::default_memory_pool();
  const auto list = [&](const std::shared_ptr<arrow::Array>& values) -> std::shared_ptr<arrow::Array> {
    return arrow::ListArray::FromArrays(*offsets32, *values, pool).ValueOrDie();
  };
  const std::shared_ptr<arrow::Array> structs =
      arrow::StructArray::Make({sparse, numeric_column<arrow::Int64Type>(numbers)},
                               std::vector<std::string>{"name", "n"})
          .ValueOrDie();
  const std::shared_ptr<arrow::Array> map = arrow::MapArray::FromArrays(offsets32, distinct, sparse, pool).ValueOrDie();
  // 2,049 rows that cycle through 39 short values, a long value that takes
  // the dictionary past its limit, and values each its own: the page's last
  // entry, the long value, is used only in the last row of the last page of
  // indices, several pages after the first.
  const std::shared_ptr<arrow::Array> late = strings_column(3000, [&](int64_t row) {
    if (row < 2049) return "c" + std::to_string(row % 39);
    return row == 2049 ? std::string(60, 'x') : numbered("u")(row);
  });
  // 300 rows that cycle through 5 values, then 300 values each its own: of
  // two row groups of 300 rows, only the second falls back to plain pages,
  // and every index of the first is below 5.
  const std::shared_ptr<arrow::Array> second_falls_back =
      strings_column(600, [&](int64_t row) { return row < 300 ? "c" + std::to_string(row % 5) : numbered("u")(row); });

  struct Case {
    std::string name;
    std::shared_ptr<arrow::Array> column;  // column 'c'
    int leaf;                              // the leaf of 'c' that holds the damaged chunk
    PageLayout layout;
    parquet::Compression::type compression;
    int group;         // the row group of the damaged chunk
    bool plain_first;  // whether row group 0 holds its plain pages before its pages of indices
  };
  const auto none = parquet::Compression::UNCOMPRESSED;
  const PageLayout v1{1 << 20, 300, false, false};
  const PageLayout v2{1 << 20, 300, true, false};
  const PageLayout stored{1 << 20, 300, false, true};  // with the Arrow schema, which names large_string
  const std::vector<Case> cases{
      {"string", distinct, 0, v1, none, 0, false},
      {"string, data page v2", distinct, 0, v2, none, 0, false},
      {"string past the first page of indices", late, 0, v1, none, 0, false},
      {"string with nulls", sparse, 0, v1, none, 0, false},
      {"string with nulls, data page v2", sparse, 0, v2, none, 0, false},
      {"string, Snappy", distinct, 0, v1, parquet::Compression::SNAPPY, 0, false},
      {"string, Zstd, data page v2", distinct, 0, v2, parquet::Compression::ZSTD, 0, false},
      {"binary", arrow::MakeArray(bytes), 0, v1, none, 0, false},
      {"large_string with nulls", fft::testing::large_utf8_column(words), 0, stored, none, 0, false},
      {"list", list(distinct), 0, v1, none, 0, false},
      {"list with nulls, data page v2, Snappy", list(sparse), 0, v2, parquet::Compression::SNAPPY, 0, false},
      {"struct with nulls", structs, 0, v1, none, 0, false},
      {"map keys", map, 0, v1, none, 0, false},
      {"map values with nulls, data page v2", map, 1, v2, none, 0, false},
      {"second row group", distinct, 0, {300, 300, false, false}, none, 1, false},
      {"second row group, the first never falls back", second_falls_back, 0, {300, 300, false, false}, none, 1, false},
      {"plain pages first", distinct, 0, {300, 300, false, false}, none, 0, true},
  };
  const std::vector<std::string> only_c{"c"};
  for (const Case& c : cases) {
    CAPTURE(c.name);
    // A clean string column before 'c', which the error does not name.
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("before", arrow::utf8()), arrow::field("c", c.column->type())}),
        {strings_column(c.column->length(), [](int64_t row) { return "w" + std::to_string(row % 5); }), c.column});
    const std::string clean = (dir.path / (c.name + ".parquet")).string();
    write_pages(clean, *table, c.layout, c.compression);
    const int leaf = c.leaf + 1;  // in the file
    const std::vector<bool> plain = plain_data_pages(clean, c.group, leaf);
    REQUIRE(std::count(plain.begin(), plain.end(), true) > 0);
    REQUIRE(std::count(plain.begin(), plain.end(), false) > 0);
    REQUIRE(plain.front() == false);
    if (c.plain_first) {
      plain_pages_first(clean, leaf);
      REQUIRE(plain_data_pages(clean, 0, leaf).front() == true);
    }
    const std::vector<std::string> written = page_values(clean, leaf);
    // The page's last entry cut off, so that the rows that use it point one
    // past the page; and every entry cut off.
    std::vector<std::pair<std::string, int32_t>> damaged;
    for (const bool all : {false, true}) {
      const std::string path = (dir.path / (c.name + (all ? "-none" : "-one") + ".parquet")).string();
      write_contents(path, file_contents(clean));
      int32_t count = 0;
      const int32_t declared = declare_dictionary_entries(path, c.group, leaf, [&](int32_t entries) {
        count = all ? 0 : entries - 1;
        return count;
      });
      REQUIRE(declared > 1);
      damaged.emplace_back(path, count);
    }
    // The values of the leaf, `batch_size` rows a batch, as the engine reads
    // them from every row group of the file at `path`.
    const auto read_leaf = [&](const std::string& path, int64_t batch_size, const std::vector<std::string>* columns,
                               std::vector<std::string>& out) {
      auto source = fft::open_source({path});
      auto readers = source->readers(1, columns);
      for (const fft::Task& task : source->plan_tasks()) {
        readers[0]->read_batches(task, batch_size, [&](fft::Batch batch) {
          const auto name = std::find(batch.names.begin(), batch.names.end(), "c");
          REQUIRE(name != batch.names.end());
          int seen = 0;
          leaf_values(batch.cols[static_cast<std::size_t>(name - batch.names.begin())]->data(), c.leaf, seen, out);
        });
      }
    };
    // Batches of 7 rows, and of the engine's 65,536, which is one batch a
    // row group here.
    for (const int64_t batch_size : {int64_t{7}, int64_t{65536}}) {
      CAPTURE(batch_size);
      for (const std::vector<std::string>* columns : {static_cast<const std::vector<std::string>*>(nullptr), &only_c}) {
        CAPTURE(columns == nullptr);
        std::vector<std::string> values;
        read_leaf(clean, batch_size, columns, values);
        REQUIRE(values == written);
        for (const auto& [path, count] : damaged) {
          CAPTURE(count);
          values.clear();
          REQUIRE_THROWS_WITH(read_leaf(path, batch_size, columns, values),
                              path + ": failed to read row group " + std::to_string(c.group) +
                                  ": column 'c' has a dictionary index outside its dictionary: Index " +
                                  std::to_string(count) + " out of bounds");
          // What comes out before the error is what the file holds.
          REQUIRE(values.size() < written.size());
          REQUIRE(std::equal(values.begin(), values.end(), written.begin()));
        }
      }
    }
  }
}

namespace {

// 3,000 strings: 2,049 rows that cycle through 39 short values, a long value
// that takes a dictionary page of 300 bytes past its limit, and values each
// its own. As write_pages writes them with that limit, the dictionary page
// holds 40 values, its last entry, the long value, is used only in the last
// row of the last of several pages of indices, and plain pages follow.
std::shared_ptr<arrow::Array> last_entry_used_late() {
  return strings_column(3000, [](int64_t row) {
    if (row < 2049) return "c" + std::to_string(row % 39);
    const std::string digits = std::to_string(row);
    return row == 2049 ? std::string(60, 'x') : "u" + std::string(4 - digits.size(), '0') + digits;
  });
}

}  // namespace

TEST_CASE("an index past the dictionary page is refused in a page of indices that follows a plain page") {
  // Arrow's reader decodes a page of indices that follows a plain page
  // against a dictionary that already holds the plain page's values, which
  // neither the check of each batch nor the second read of the pages before
  // the first plain page sees: such a page is bounded as it passes.
  TempDir dir;
  const std::shared_ptr<arrow::Array> strings = last_entry_used_late();
  const auto table = arrow::Table::Make(arrow::schema({arrow::field("c", strings->type())}), {strings});
  const auto none = parquet::Compression::UNCOMPRESSED;
  const std::vector<std::tuple<std::string, bool, parquet::Compression::type, bool>> layouts{
      {"v1", false, none, false},
      {"v2, Snappy", true, parquet::Compression::SNAPPY, false},
      {"format 1.0", false, none, true}};
  for (const auto& [name, v2, compression, format_1_0] : layouts) {
    CAPTURE(name);
    const std::string clean = (dir.path / (name + ".parquet")).string();
    write_pages(clean, *table, {1 << 20, 300, v2, false}, compression, false, format_1_0);
    const std::vector<bool> written_order = plain_data_pages(clean, 0, 0);
    // A page of indices stays in front of the plain pages, so that Arrow's
    // reader inserts the dictionary before it reads a plain value.
    REQUIRE(std::count(written_order.begin(), written_order.end(), false) > 1);
    REQUIRE(written_order.front() == false);
    REQUIRE(written_order.back() == true);
    last_page_of_indices_last(clean, 0);
    const std::vector<bool> moved = plain_data_pages(clean, 0, 0);
    REQUIRE(moved.front() == false);
    REQUIRE(moved[moved.size() - 2] == true);
    REQUIRE(moved.back() == false);
    // The page's last entry cut off, which only the moved page uses; and
    // every entry cut off, which the first index of the first page uses: the
    // error names the first index past the page in the chunk.
    std::vector<std::string> damaged;
    for (const int32_t count : {39, 0}) {
      damaged.push_back((dir.path / (name + "-" + std::to_string(count) + ".parquet")).string());
      write_contents(damaged.back(), file_contents(clean));
      REQUIRE(declare_dictionary_entries(damaged.back(), 0, 0, [&](int32_t) { return count; }) == 40);
    }
    const std::vector<std::string> written = page_values(clean, 0);
    for (const int64_t batch_size : {int64_t{7}, int64_t{65536}}) {
      CAPTURE(batch_size);
      std::vector<std::size_t> batches;
      std::vector<std::string> values;
      engine_values(clean, batch_size, nullptr, values, batches);
      REQUIRE(values == written);
      for (std::size_t i = 0; i < damaged.size(); ++i) {
        const std::string& path = damaged[i];
        CAPTURE(path);
        values.clear();
        REQUIRE_THROWS_WITH(engine_values(path, batch_size, nullptr, values, batches),
                            path +
                                ": failed to read row group 0: column 'c' has a dictionary index outside its "
                                "dictionary: Index " +
                                (i == 0 ? "39" : "0") + " out of bounds");
        // What comes out before the error is what the file holds.
        REQUIRE(values.size() < written.size());
        REQUIRE(std::equal(values.begin(), values.end(), written.begin()));
      }
    }
  }
}

namespace {

// The unsigned LEB128 varint of `value`, as Parquet stores the header of a
// run of indices and Thrift's compact encoding an integer.
std::string leb128(uint64_t value) {
  std::string out;
  do {
    const auto low = static_cast<uint8_t>(value & 0x7fu);
    value >>= 7;
    out.push_back(static_cast<char>(value != 0 ? low | 0x80u : low));
  } while (value != 0);
  return out;
}

// Moves data pages `moved` (positions in column chunk (0, `leaf`) of the
// file at `path`), pages of dictionary indices, behind the chunk's plain
// pages, in that order.
void move_behind_plain_pages(const std::string& path, int leaf, const std::vector<std::size_t>& moved) {
  const std::vector<bool> plain = plain_data_pages(path, 0, leaf);
  std::vector<std::size_t> order;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    if (std::find(moved.begin(), moved.end(), i) == moved.end()) order.push_back(i);
  }
  for (const std::size_t page : moved) {
    REQUIRE(page < plain.size());
    REQUIRE_FALSE(plain[page]);
    order.push_back(page);
  }
  reorder_data_pages(path, leaf, order);
}

// Rewrites data page `page` (counted among the chunk's data pages, in the
// order the chunk holds them) of column chunk (0, 0) of the uncompressed
// file at `path`, a page of dictionary indices with a value in every slot,
// so that its indices end after the first `kept` of them, with the one at
// `at` set to `outside`. The indices become one bit-packed run after the
// byte that states their bit width: the run's header states ceil(kept / 8)
// groups of 8 values, and its bytes hold the first `kept`, the first value
// in the lowest bits. With `truncate`, the page is the chunk's last, it ends
// with the byte that holds the last bit of them, and its header states its
// new size; the chunk's bytes after it stay, and Arrow's page reader, which
// stops at the values the chunk states, does not read them. Otherwise
// `kept` is a multiple of 8, and the run is followed by a zero byte, the
// header of a run of no values, which ends the decoding, and zeros up to
// the page's size. Returns the count of indices the page held.
int cut_indices(const std::string& path, std::size_t page, int kept, int at, int32_t outside, bool truncate) {
  std::shared_ptr<parquet::Page> found;
  bool last = false;
  const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
  const parquet::ColumnDescriptor& column = *file->metadata()->schema()->Column(0);
  {
    const std::shared_ptr<parquet::RowGroupReader> row_group = file->RowGroup(0);
    REQUIRE(row_group->metadata()->ColumnChunk(0)->compression() == parquet::Compression::UNCOMPRESSED);
    const std::unique_ptr<parquet::PageReader> pages = row_group->GetColumnPageReader(0);
    std::size_t seen = 0;
    while (const std::shared_ptr<parquet::Page> next = pages->NextPage()) {
      if (next->type() != parquet::PageType::DATA_PAGE && next->type() != parquet::PageType::DATA_PAGE_V2) continue;
      if (seen++ == page) found = next;
    }
    last = seen == page + 1;
  }
  REQUIRE(found != nullptr);
  const auto& data = static_cast<const parquet::DataPage&>(*found);
  REQUIRE(data.encoding() == parquet::Encoding::RLE_DICTIONARY);
  const std::string body(reinterpret_cast<const char*>(data.data()), static_cast<std::size_t>(data.size()));
  // The levels in front of the indices: a version 2 page states their
  // lengths in its header, and a version 1 page holds each length in 4
  // little-endian bytes in front of them.
  std::size_t levels = 0;
  if (data.type() == parquet::PageType::DATA_PAGE_V2) {
    const auto& v2 = static_cast<const parquet::DataPageV2&>(data);
    levels = static_cast<std::size_t>(v2.repetition_levels_byte_length()) +
             static_cast<std::size_t>(v2.definition_levels_byte_length());
  } else {
    for (const bool present : {column.max_repetition_level() > 0, column.max_definition_level() > 0}) {
      if (!present) continue;
      uint32_t length = 0;
      std::memcpy(&length, body.data() + levels, 4);
      levels += 4 + length;
    }
  }
  const int count = data.num_values();
  std::vector<int32_t> indices(static_cast<std::size_t>(count));
  auto decoder = parquet::MakeDictDecoder<parquet::ByteArrayType>(&column);
  decoder->SetData(count, data.data() + levels, static_cast<int>(body.size() - levels));
  REQUIRE(decoder->DecodeIndices(count, indices.data()) == count);
  REQUIRE(0 <= at);
  REQUIRE(at < kept);
  REQUIRE(kept < count);
  indices.resize(static_cast<std::size_t>(kept));
  indices[static_cast<std::size_t>(at)] = outside;
  int width = static_cast<uint8_t>(body[levels]);
  while ((outside >> width) != 0) ++width;
  std::string bits(static_cast<std::size_t>((kept * width + 7) / 8), '\0');
  for (int i = 0; i < kept; ++i) {
    for (int bit = 0; bit < width; ++bit) {
      if (((indices[static_cast<std::size_t>(i)] >> bit) & 1) == 0) continue;
      const int position = i * width + bit;
      char& byte = bits[static_cast<std::size_t>(position / 8)];
      byte = static_cast<char>(static_cast<uint8_t>(byte) | (1u << (position % 8)));
    }
  }
  std::string fresh = body.substr(0, levels) + static_cast<char>(width) +
                      leb128(((static_cast<uint64_t>(kept) + 7) / 8 << 1) | 1u) + bits;
  std::string bytes = file_contents(path);
  const std::size_t start = bytes.find(body);
  REQUIRE(start != std::string::npos);
  REQUIRE(bytes.find(body, start + 1) == std::string::npos);
  if (truncate) {
    REQUIRE(last);
    // The bytes hold no more values than `kept`, which Arrow's decoder
    // decodes from a last run that ends inside its last group of 8.
    REQUIRE(static_cast<int>(bits.size()) * 8 - kept * width < width);
    REQUIRE(fresh.size() < body.size());
    // Arrow's writer opens a page header with the page's type, its size
    // uncompressed and its size compressed, each an i32 (0x15) that holds a
    // zigzag varint; the new size takes as many bytes as the old one.
    const auto opening = [&](std::size_t size) {
      const std::string type = leb128(data.type() == parquet::PageType::DATA_PAGE_V2 ? 3u << 1 : 0u);
      const std::string stated = leb128(static_cast<uint64_t>(size) << 1);
      return "\x15" + type + "\x15" + stated + "\x15" + stated;
    };
    const std::string old = opening(body.size());
    const std::size_t header = bytes.rfind(old, start);
    REQUIRE(header != std::string::npos);
    REQUIRE(start - header < 64);
    REQUIRE(opening(fresh.size()).size() == old.size());
    bytes.replace(header, old.size(), opening(fresh.size()));
  } else {
    REQUIRE(kept % 8 == 0);
    fresh.push_back('\0');
    REQUIRE(fresh.size() <= body.size());
    fresh.resize(body.size(), '\0');
  }
  bytes.replace(start, fresh.size(), fresh);
  write_contents(path, bytes);
  return count;
}

}  // namespace

TEST_CASE("an index past the dictionary page is refused before a batch holds it in a page of indices that ends early") {
  // Arrow's reader decodes a page of indices a batch's rows at a time, and
  // refuses it only at the end of its indices, so a batch whose indices end
  // before that is handed on. A page that follows a plain page is checked as
  // it passes, up to that end; a page before the first plain page is checked
  // by the check of each batch, whose dictionary then holds only the
  // dictionary page's values. REGRESSION: the check of a page that follows a
  // plain page decodes, when its indices end, the step that met that end
  // again, one index at a time. It used to leave that step unchecked, and a
  // batch whose dictionary held a plain page's values passed an index at the
  // dictionary page's count, read as the first plain value.
  TempDir dir;
  // 600 values drawn from 30 by a hash of their position, so that no two
  // pages of indices hold the same bytes; 60 of a value of 300 bytes, which
  // the writer, looking at the dictionary every 50 values or so, finds past
  // its limit; then values each its own. The dictionary page holds 31
  // values, so every page of indices takes 5 bits an index, as does the
  // count 31; several pages of indices, of about 100 values each, hold the
  // first 650 values or so, and plain pages the rest.
  const auto values_of = [](int64_t count, int64_t repeated) {
    return strings_column(count, [repeated](int64_t at) {
      const std::string digits = std::to_string(at);
      const uint64_t drawn = (static_cast<uint64_t>(at) * 0x9e3779b97f4a7c15u >> 58) % 30;
      if (at < repeated) return "c" + std::to_string(drawn);
      return at < repeated + 60 ? std::string(300, 'x') : "u" + std::string(5 - digits.size(), '0') + digits;
    });
  };
  // Lists of `per_row` of `strings`.
  const auto lists_of = [](const std::shared_ptr<arrow::Array>& strings, int per_row) {
    std::vector<std::optional<int32_t>> offsets;
    for (int64_t offset = 0; offset <= strings->length(); offset += per_row) {
      offsets.emplace_back(static_cast<int32_t>(offset));
    }
    return arrow::ListArray::FromArrays(*numeric_column<arrow::Int32Type>(offsets), *strings).ValueOrDie();
  };
  const std::shared_ptr<arrow::Array> strings = values_of(720, 600);
  // With data pages of 2,048 bytes, a first page of indices of 2,300 values
  // and a second of 150, which hold the first 2,450 of these.
  const std::shared_ptr<arrow::Array> long_page = values_of(3000, 2400);
  const std::shared_ptr<arrow::Array> lists = lists_of(strings, 3);
  // 70,000 values, all but the last 2,000 of them from the 30.
  const std::shared_ptr<arrow::Array> long_strings = values_of(70000, 68000);
  const std::shared_ptr<arrow::Array> long_lists = lists_of(long_strings, 1);

  // Where the page whose indices end early lies. The pages of indices that
  // are moved behind the plain pages keep the plain values in the batch's
  // dictionary; with the plain pages first, Arrow's reader starts a new
  // dictionary at the first page of indices.
  enum class Place { last, first_last, moved_before_another, after_plain_pages_first, before_plain, across_65536 };
  struct Case {
    std::string name;
    std::shared_ptr<arrow::Array> column;  // column 'c'
    int per_row;                           // values a row
    bool data_page_v2;
    Place place;
    int at;  // the index past the dictionary page, counted in the page; -1: the last before the end
    // With `truncate`, the page ends with the bytes of the indices kept;
    // otherwise a run of no values follows them. The page keeps the most
    // indices below its count that are a multiple of 8, or with `partial` 4
    // more than one; across row 65,536, those of the rows up to 65,535,
    // rounded up to a multiple of 8.
    bool truncate;
    bool partial;
  };
  const std::vector<Case> cases{
      {"string, the last page, moved behind the plain pages", strings, 1, false, Place::last, 2, true, false},
      {"string, the last page, ending inside a group of 8", strings, 1, false, Place::last, -1, true, true},
      {"string, a page of 2,300 indices, the last", long_page, 1, false, Place::first_last, -1, true, false},
      {"string, a page of 2,300 indices, the first of the step that meets the end", long_page, 1, false,
       Place::first_last, 2048, true, false},
      {"string, data page v2, the last page", strings, 1, true, Place::last, -1, true, false},
      {"string, data page v2, the last page, its first index", strings, 1, true, Place::last, 0, true, false},
      {"string, a moved page before another", strings, 1, false, Place::moved_before_another, -1, false, false},
      {"string, data page v2, a moved page before another", strings, 1, true, Place::moved_before_another, 2, false,
       false},
      {"string, the first page after plain pages first", strings, 1, false, Place::after_plain_pages_first, -1, false,
       false},
      {"string, a page before the plain pages", strings, 1, false, Place::before_plain, 2, false, false},
      {"string, data page v2, a page before the plain pages", strings, 1, true, Place::before_plain, -1, false, false},
      {"list, the last page", lists, 3, false, Place::last, -1, true, true},
      {"list, data page v2, a moved page before another", lists, 3, true, Place::moved_before_another, 2, false, false},
      {"list, a page before the plain pages", lists, 3, false, Place::before_plain, -1, false, false},
      {"string, across row 65,536", long_strings, 1, false, Place::across_65536, 0, false, false},
      {"list of one value, data page v2, across row 65,536", long_lists, 1, true, Place::across_65536, 0, false, false},
  };
  for (const Case& c : cases) {
    CAPTURE(c.name);
    const std::string clean = (dir.path / (c.name + ".parquet")).string();
    write_pages(clean, *arrow::Table::Make(arrow::schema({arrow::field("c", c.column->type())}), {c.column}),
                {1 << 20, 300, c.data_page_v2, false}, parquet::Compression::UNCOMPRESSED, false, false,
                c.place == Place::first_last ? 2048 : 400);
    const std::vector<bool> written_order = plain_data_pages(clean, 0, 0);
    REQUIRE(written_order.front() == false);
    REQUIRE(written_order.back() == true);
    const auto indexed = static_cast<std::size_t>(std::count(written_order.begin(), written_order.end(), false));
    REQUIRE(indexed > (c.place == Place::first_last ? std::size_t{1} : std::size_t{3}));
    const int64_t rows = c.column->length();
    // The writer ends the last page of indices where it gives the dictionary
    // up, so that page can hold few rows: the second page, or the second and
    // third, are moved, or the first of a long page's column.
    switch (c.place) {
      case Place::last:
        move_behind_plain_pages(clean, 0, {1});
        break;
      case Place::first_last:
        move_behind_plain_pages(clean, 0, {0});
        break;
      case Place::moved_before_another:
        move_behind_plain_pages(clean, 0, {1, 2});
        break;
      case Place::after_plain_pages_first:
        plain_pages_first(clean, 0);
        break;
      case Place::before_plain:
        break;
      case Place::across_65536: {
        // The last pages of indices, from one that starts at row 65,000 or
        // before, moved behind the plain pages: one of them then holds row
        // 65,536.
        const std::vector<std::pair<int32_t, std::string>> in_order = data_page_contents(clean, 0, 0);
        int64_t moved_rows = 0;
        std::vector<std::size_t> moved;
        while (rows - moved_rows > 65000) {
          REQUIRE(moved.size() < indexed);
          moved.insert(moved.begin(), indexed - 1 - moved.size());
          moved_rows += in_order[moved.front()].first / c.per_row;
        }
        move_behind_plain_pages(clean, 0, moved);
        break;
      }
    }
    const std::vector<bool> plain = plain_data_pages(clean, 0, 0);
    const std::vector<std::pair<int32_t, std::string>> contents = data_page_contents(clean, 0, 0);
    const auto first_plain = static_cast<std::size_t>(std::find(plain.begin(), plain.end(), true) - plain.begin());
    // The page whose indices end early.
    std::size_t page = 0;
    switch (c.place) {
      case Place::last:
      case Place::first_last:
        page = plain.size() - 1;
        break;
      case Place::moved_before_another:
        page = plain.size() - 2;
        break;
      case Place::after_plain_pages_first:
        page = static_cast<std::size_t>(std::find(plain.begin(), plain.end(), false) - plain.begin());
        break;
      case Place::before_plain:
        page = first_plain - 2;
        break;
      case Place::across_65536:
        for (int64_t held = 0; page < contents.size(); ++page) {
          held += contents[page].first / c.per_row;
          if (held > 65536) break;
        }
        break;
    }
    REQUIRE(page < plain.size());
    REQUIRE_FALSE(plain[page]);
    REQUIRE((c.place == Place::before_plain) == (page < first_plain));
    int64_t before = 0;
    for (std::size_t earlier = 0; earlier < page; ++earlier) before += contents[earlier].first;
    REQUIRE(before % c.per_row == 0);
    const int32_t count = contents[page].first;
    int at = c.at;
    int kept = c.partial ? (count - 5) / 8 * 8 + 4 : (count - 1) / 8 * 8;
    if (c.place == Place::across_65536) {
      // The index past the page in the batch of rows 0 to 65,535, and the
      // end of the indices after that batch.
      at = static_cast<int>(std::max<int64_t>(0, int64_t{65530} * c.per_row - before));
      kept = static_cast<int>((int64_t{65536} * c.per_row - before + 7) / 8 * 8);
    }
    if (at < 0) at = kept - 1;
    // Two steps of 1,024 indices pass before the one that meets the end.
    if (c.place == Place::first_last) REQUIRE(kept > 2048);
    const std::string damaged = (dir.path / (c.name + "-damaged.parquet")).string();
    write_contents(damaged, file_contents(clean));
    const int32_t entries = dictionary_page_count(clean, 0, 0);
    REQUIRE(entries == 31);
    REQUIRE(cut_indices(damaged, page, kept, at, entries, c.truncate) == count);
    const std::string message = damaged +
                                ": failed to read row group 0: column 'c' has a dictionary index outside its "
                                "dictionary: Index " +
                                std::to_string(entries) + " out of bounds";
    const std::vector<std::string> written = page_values(clean, 0);
    const std::vector<int64_t> batch_sizes =
        c.place == Place::across_65536 ? std::vector<int64_t>{65536} : std::vector<int64_t>{1, 2, 7, 64, 65536};
    for (const int64_t batch_size : batch_sizes) {
      CAPTURE(batch_size);
      std::vector<std::size_t> batches;
      std::vector<std::string> values;
      engine_values(clean, batch_size, nullptr, values, batches);
      REQUIRE(values == written);
      values.clear();
      // A page that follows a plain page is checked when Arrow's reader
      // reads its first row; one before the plain pages, when a batch holds
      // its index past the page. Either is refused, naming that index, when
      // the batch that reads that row ends before the page's indices do; and
      // by Arrow's reader otherwise.
      const int64_t checked = (c.place == Place::before_plain ? before + at : before) / c.per_row;
      const int64_t end = std::min((checked / batch_size + 1) * batch_size, rows);
      if (end * c.per_row <= before + kept) {
        REQUIRE_THROWS_WITH(engine_values(damaged, batch_size, nullptr, values, batches), message);
      } else {
        REQUIRE_THROWS_WITH(engine_values(damaged, batch_size, nullptr, values, batches),
                            damaged +
                                ": failed to read row group 0: column 'c' cannot be decoded: IOError: Unexpected end "
                                "of stream");
      }
      // What comes out before the error is what the file holds, and stops
      // before the index past the page.
      REQUIRE(std::cmp_less_equal(values.size(), before + at));
      REQUIRE(std::equal(values.begin(), values.end(), written.begin()));
    }
  }
}

TEST_CASE("a page of indices with fewer definition levels than values is refused") {
  // REGRESSION: the indices of such a page are counted from its definition
  // levels, which are decoded until they end, and Arrow's reader then refuses
  // the page. Counting them with Arrow's CountUpTo ended the process instead,
  // in a debug build of Arrow, which asserts there that the levels fill the
  // page. The page here follows a plain page, so it is bounded as it passes.
  TempDir dir;
  const std::shared_ptr<arrow::Array> strings = last_entry_used_late();
  const auto table = arrow::Table::Make(arrow::schema({arrow::field("c", strings->type())}), {strings});
  for (const bool v2 : {false, true}) {
    CAPTURE(v2);
    const std::string path = (dir.path / (v2 ? "v2.parquet" : "v1.parquet")).string();
    write_pages(path, *table, {1 << 20, 300, v2, false});
    // The last page of indices holds a value in each of its rows, whose
    // definition levels are one run: its length doubled, then the level 1.
    // A version 1 page holds the 4 bytes of their length in front of them.
    const std::vector<bool> plain = plain_data_pages(path, 0, 0);
    const auto last = static_cast<std::size_t>(std::find(plain.begin(), plain.end(), true) - plain.begin()) - 1;
    const auto [values, data] = data_page_contents(path, 0, 0).at(last);
    REQUIRE(values < 64);
    std::string bytes = file_contents(path);
    const std::size_t at = bytes.find(data);
    REQUIRE(at != std::string::npos);
    REQUIRE(bytes.find(data, at + 1) == std::string::npos);
    const std::size_t run = at + (v2 ? std::size_t{0} : std::size_t{4});
    if (!v2) REQUIRE(bytes.substr(at, 4) == std::string("\x02\x00\x00\x00", 4));
    REQUIRE(bytes.substr(run, 2) == std::string{static_cast<char>(values << 1), '\x01'});
    bytes[run] = static_cast<char>((values - 1) << 1);
    write_contents(path, bytes);
    REQUIRE(last_page_of_indices_last(path, 0) == last);
    for (const int64_t batch_size : {int64_t{7}, int64_t{65536}}) {
      CAPTURE(batch_size);
      auto source = fft::open_source({path});
      auto readers = source->readers(1, nullptr);
      REQUIRE_THROWS_WITH(readers[0]->read_batches(source->plan_tasks()[0], batch_size, [](fft::Batch) {}),
                          path +
                              ": failed to read row group 0: column 'c' cannot be decoded: IOError: Number of decoded "
                              "rep / def levels do not match num_values in page header");
    }
  }
}

TEST_CASE("a dictionary page that repeats a value is refused, and one that does not is read as written") {
  // Arrow's reader of strings as a dictionary keeps each value of the page
  // once and the indices as they are, so every value after a repeat would
  // come out as the one after it, without an error while no row uses the
  // page's last value.
  TempDir dir;
  struct Case {
    std::string name;
    std::shared_ptr<arrow::Array> strings;  // column 'c'
    PageLayout layout;
    int damaged_group;  // the row group whose dictionary page repeats a value
    std::string old_value;
    std::string new_value;
    bool plain_first;  // whether row group 0 holds its plain pages before its pages of indices
  };
  // The 13 values in the page; rows that use all but the last, rows that use
  // all, and those of the first twice, in two row groups.
  const std::vector<int32_t> twelve = runs_of_indices(11, 1);
  const std::shared_ptr<arrow::Array> unused_last = thirteen_value_column(twelve);
  const std::shared_ptr<arrow::Array> used_last = thirteen_value_column(runs_of_indices(12, 1));
  const std::shared_ptr<arrow::Array> twice = thirteen_value_column(runs_of_indices(11, 2));
  std::vector<std::optional<int32_t>> offsets;
  for (int32_t offset = 0; offset <= static_cast<int32_t>(twelve.size()); offset += 3) offsets.emplace_back(offset);
  const std::shared_ptr<arrow::Array> lists =
      arrow::ListArray::FromArrays(*numeric_column<arrow::Int32Type>(offsets), *unused_last).ValueOrDie();
  // 3,000 values, each its own: with a dictionary page limit of 600 bytes a
  // page holds the first few dozen and plain pages hold the rest, which add
  // more new values to the reader's dictionary than the page repeats.
  const std::shared_ptr<arrow::Array> distinct = strings_column(3000, [](int64_t row) {
    const std::string digits = std::to_string(row);
    return "u" + std::string(4 - digits.size(), '0') + digits;
  });
  // 200 values of 300 bytes, each its own, that share their first 296 bytes:
  // the page holds the first 50. Once it repeats a value, a batch that holds
  // plain rows has the first plain value where the page's last value was,
  // and only all 300 bytes of the two tell them apart.
  const std::string prefix(295, 'x');
  const std::shared_ptr<arrow::Array> long_distinct = strings_column(200, [&prefix](int64_t row) {
    const std::string digits = std::to_string(row);
    return prefix + "u" + std::string(4 - digits.size(), '0') + digits;
  });
  const std::vector<Case> cases{
      {"last value unused", unused_last, {1 << 20, 0, false, false}, 0, "bb", "aa", false},
      {"last value used", used_last, {1 << 20, 0, false, false}, 0, "bb", "aa", false},
      {"stored schema", unused_last, {1 << 20, 0, false, true}, 0, "bb", "aa", false},
      {"second row group", twice, {240, 0, false, false}, 1, "bb", "aa", false},
      {"list", lists, {1 << 20, 0, false, false}, 0, "bb", "aa", false},
      {"plain pages after", distinct, {1 << 20, 600, false, false}, 0, "u0001", "u0000", false},
      {"plain pages after, data page v2", distinct, {1 << 20, 600, true, false}, 0, "u0001", "u0000", false},
      {"plain pages after, values of 300 bytes",
       long_distinct,
       {1 << 20, 600, false, false},
       0,
       prefix + "u0001",
       prefix + "u0000",
       false},
      {"plain pages first", distinct, {1500, 600, false, false}, 0, "u0001", "u0000", true},
      {"plain pages first, then a repeat", distinct, {1500, 600, false, false}, 1, "u1501", "u1500", true},
  };
  const std::vector<std::string> only_c{"c"};
  for (const Case& c : cases) {
    CAPTURE(c.name);
    // A clean string column before 'c', so that 'c' is leaf 1.
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("before", arrow::utf8()), arrow::field("c", c.strings->type())}),
        {strings_column(c.strings->length(), [](int64_t row) { return "w" + std::to_string(row % 5); }), c.strings});
    const std::string clean = (dir.path / (c.name + ".parquet")).string();
    write_pages(clean, *table, c.layout);
    if (c.layout.dictionary_limit > 0) {
      const std::vector<bool> plain = plain_data_pages(clean, 0, 1);
      REQUIRE(std::count(plain.begin(), plain.end(), true) > 0);
      REQUIRE(std::count(plain.begin(), plain.end(), false) > 0);
      REQUIRE(plain.front() == false);
    }
    if (c.plain_first) {
      plain_pages_first(clean, 1);
      REQUIRE(plain_data_pages(clean, 0, 1).front() == true);
    }
    const std::string damaged = (dir.path / (c.name + "-damaged.parquet")).string();
    write_contents(damaged, file_contents(clean));
    repeat_dictionary_value(damaged, c.damaged_group, 1, c.old_value, c.new_value);
    const std::string message = damaged + ": failed to read row group " + std::to_string(c.damaged_group) +
                                ": column 'c' has a dictionary page that repeats a value";
    // Batches of 7 rows, and one batch a row group, which also reads the
    // plain pages that follow a dictionary page into the batch's dictionary.
    for (const int64_t batch_size : {int64_t{7}, int64_t{1} << 20}) {
      CAPTURE(batch_size);
      for (const std::vector<std::string>* columns : {static_cast<const std::vector<std::string>*>(nullptr), &only_c}) {
        CAPTURE(columns == nullptr);
        std::vector<std::size_t> batches;
        std::vector<std::string> values;
        engine_values(clean, batch_size, columns, values, batches);
        REQUIRE(values == page_values(clean, 1));
        values.clear();
        REQUIRE_THROWS_WITH(engine_values(damaged, batch_size, columns, values, batches), message);
        // What comes out before the error is what the file holds: the rows
        // of plain pages that come before any page of indices, and nothing
        // of the damaged row group otherwise.
        const std::vector<std::string> held = page_values(damaged, 1);
        REQUIRE(values.size() <= held.size());
        REQUIRE(std::equal(values.begin(), values.end(), held.begin()));
        if (!c.plain_first || c.damaged_group != 0) REQUIRE(batches[static_cast<std::size_t>(c.damaged_group)] == 0);
      }
    }
  }
}

TEST_CASE("a dictionary page that repeats a value is refused when plain pages restore its count") {
  // A batch's dictionary that holds as many values as the dictionary page
  // states shows that the page repeats none only while no plain page has
  // gone to Arrow: the new values of the plain pages that follow fill the
  // places that a repeat leaves. Here the page holds its first value twice
  // and plain pages hold one new value, so a batch of the whole row group
  // has a dictionary of exactly the page's count, and every value after the
  // repeat would come out as the one after it without an error.
  TempDir dir;
  // Rows 0 to 99 hold "v000" to "v099" and the 1,400 rows after them "zzzz".
  // The writer looks at the dictionary page every 50 values, and with a
  // limit of 600 bytes ends it after the first 100 values, which take 8
  // bytes each as PLAIN stores them.
  const std::shared_ptr<arrow::Array> strings = strings_column(1500, [](int64_t row) {
    const std::string digits = std::to_string(row);
    return row < 100 ? "v" + std::string(3 - digits.size(), '0') + digits : std::string("zzzz");
  });
  const std::string clean = (dir.path / "strings.parquet").string();
  write_pages(clean, *arrow::Table::Make(arrow::schema({arrow::field("c", strings->type())}), {strings}),
              {1 << 20, 600, false, false});
  REQUIRE(dictionary_page_count(clean, 0, 0) == 100);
  const std::vector<bool> plain = plain_data_pages(clean, 0, 0);
  REQUIRE(plain.front() == false);
  REQUIRE(plain.back() == true);
  const std::string damaged = (dir.path / "damaged.parquet").string();
  write_contents(damaged, file_contents(clean));
  repeat_dictionary_value(damaged, 0, 0, "v001", "v000");
  for (const int64_t batch_size : {int64_t{1} << 20, int64_t{7}}) {
    CAPTURE(batch_size);
    std::vector<std::size_t> batches;
    std::vector<std::string> values;
    engine_values(clean, batch_size, nullptr, values, batches);
    REQUIRE(values == page_values(clean, 0));
    values.clear();
    REQUIRE_THROWS_WITH(
        engine_values(damaged, batch_size, nullptr, values, batches),
        damaged + ": failed to read row group 0: column 'c' has a dictionary page that repeats a value");
    REQUIRE(values.empty());
  }
}

TEST_CASE("an extension column stored as a dictionary is refused by name, and the columns beside it are read") {
  // Arrow's reader wraps what it reads of an extension column in the
  // extension type, and ends the process when a read of a dictionary column
  // gives no chunk, as the read past a row group's last row does. Such a
  // column is refused when its file is opened, before Arrow reads a row of
  // it. Each batch that arrives here ends the read with an exception, so
  // that a reader that let the column through fails before that last read.
  TempDir dir;
  const std::string path = (dir.path / "extension.parquet").string();
  const std::shared_ptr<arrow::Array> storage =
      arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::utf8()),
                                         numeric_column<arrow::Int32Type>({0, 1, 0, 2}), utf8_column({"a", "b", "c"}))
          .ValueOrDie();
  const std::shared_ptr<arrow::DataType> type = arrow::extension::opaque(storage->type(), "thing", "vendor");
  const std::shared_ptr<arrow::Array> x = f64_column({1.0, 2.0, 3.0, 4.0});
  write_pages(path,
              *arrow::Table::Make(arrow::schema({arrow::field("e", type), arrow::field("x", x->type())}),
                                  {arrow::ExtensionType::WrapArray(type, storage), x}),
              {1 << 20, 0, false, true});
  auto source = fft::open_source({path});
  const std::vector<std::string> only_e{"e"};
  for (const std::vector<std::string>* columns : {static_cast<const std::vector<std::string>*>(nullptr), &only_e}) {
    CAPTURE(columns == nullptr);
    auto readers = source->readers(1, columns);
    REQUIRE_THROWS_WITH(readers[0]->read_batches(source->plan_tasks()[0], 7,
                                                 [](fft::Batch) { throw std::runtime_error("a batch arrived"); }),
                        path +
                            ": column 'e' has an extension with dictionary storage, which cannot be streamed; leave it "
                            "out with a Select step");
  }
  const std::vector<std::string> only_x{"x"};
  const fft::Batch read = read_task(*source, 0, &only_x);
  REQUIRE(read.names == only_x);
  REQUIRE(read.cols[0]->Equals(*x));
}

TEST_CASE("checking a mixed dictionary and plain chunk reads the original open file") {
  TempDir dir;
  const auto path = (dir.path / "strings.parquet").string();
  std::vector<std::optional<std::string>> values;
  for (int i = 0; i < 400; ++i) values.emplace_back(std::string(300, 'x') + std::to_string(i));
  const auto words = utf8_column(values);
  write_pages(path, *arrow::Table::Make(arrow::schema({arrow::field("s", words->type())}), {words}),
              {200, 1000, false, true});
  const auto pages = plain_data_pages(path, 1, 0);
  REQUIRE_FALSE(pages.front());
  REQUIRE(pages.back());

  auto source = fft::open_source({path});
  REQUIRE(source->plan_tasks().size() == 2);
  auto readers = source->readers(1, nullptr);
  std::vector<std::optional<std::string>> read;
  const auto collect = [&](fft::Batch batch) {
    const auto& strings = static_cast<const arrow::DictionaryArray&>(*batch.cols.front());
    const auto& entries = static_cast<const arrow::StringArray&>(*strings.dictionary());
    for (int64_t row = 0; row < strings.length(); ++row)
      read.emplace_back(entries.GetString(strings.GetValueIndex(row)));
  };
  readers.front()->read_batches(source->plan_tasks()[0], 200, collect);
  std::filesystem::rename(path, dir.path / "moved.parquet");
  readers.front()->read_batches(source->plan_tasks()[1], 200, collect);
  REQUIRE(read == values);
}

namespace {

// The bytes of the file at `path` with the dictionary page of column chunk
// (0, `leaf`) zeroed, header and values: a read of the chunk's pages that
// starts there fails.
std::string zero_dictionary_page(const std::string& path, int leaf) {
  std::size_t start = 0;
  std::size_t end = 0;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(0);
    const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(leaf);
    REQUIRE(chunk->has_dictionary_page());
    start = static_cast<std::size_t>(chunk->dictionary_page_offset());
    end = static_cast<std::size_t>(chunk->data_page_offset());
  }
  std::string bytes = file_contents(path);
  REQUIRE(start < end);
  REQUIRE(end <= bytes.size());
  std::fill(bytes.begin() + static_cast<std::ptrdiff_t>(start), bytes.begin() + static_cast<std::ptrdiff_t>(end), '\0');
  return bytes;
}

// The bytes of the file at `path` with data page `page` of column chunk
// (0, `leaf`) zeroed, header and values: a read of the chunk's pages fails
// there.
std::string zero_data_page(const std::string& path, int leaf, std::size_t page) {
  parquet::PageLocation location{};
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::shared_ptr<parquet::PageIndexReader> index = file->GetPageIndexReader();
    const std::shared_ptr<parquet::RowGroupPageIndexReader> group_index = index->RowGroup(0);
    const std::shared_ptr<parquet::OffsetIndex> offsets = group_index->GetOffsetIndex(leaf);
    location = offsets->page_locations().at(page);
  }
  std::string bytes = file_contents(path);
  const auto start = static_cast<std::size_t>(location.offset);
  const std::size_t end = start + static_cast<std::size_t>(location.compressed_page_size);
  REQUIRE(start < end);
  REQUIRE(end <= bytes.size());
  std::fill(bytes.begin() + static_cast<std::ptrdiff_t>(start), bytes.begin() + static_cast<std::ptrdiff_t>(end), '\0');
  return bytes;
}

// The values of the first column of `batch`, a dictionary of strings.
std::vector<std::string> batch_words(const fft::Batch& batch) {
  const auto& column = static_cast<const arrow::DictionaryArray&>(*batch.cols.at(0));
  const auto& words = static_cast<const arrow::StringArray&>(*column.dictionary());
  std::vector<std::string> out;
  for (int64_t row = 0; row < column.length(); ++row) out.push_back(words.GetString(column.GetValueIndex(row)));
  return out;
}

}  // namespace

TEST_CASE("a dictionary page whose values a batch shows is read once") {
  // The reader notes the page's count and last value as Arrow reads the page,
  // and reads the page again only for a batch that does not show them: one
  // whose dictionary holds as many values as the page states while no plain
  // page has gone to Arrow, or the page's last value at the page's last
  // position, whatever its length, once one has. Here a copy of the file
  // whose dictionary page repeats a value is written over it, in place, after
  // the first batch. The chunk is smaller than the 64 KiB a reader buffers,
  // so the reading holds the original's bytes from its first batch on, and
  // only a second read of the page sees the copy.
  TempDir dir;
  struct Case {
    std::string name;
    std::shared_ptr<arrow::Array> strings;  // column 'c'
    PageLayout layout;
    bool plain_first;  // whether the plain pages are moved in front of the pages of indices
    std::string old_value;
    std::string new_value;
  };
  // 600 values, each its own, the 50th of them `length` bytes long. With a
  // dictionary page limit of 300 bytes the page holds the first 50, and
  // plain pages hold the other 550. Batches of 10 rows then end where the
  // plain rows end. A read of rows on both sides of that point comes as two
  // batches, and the first, of plain rows, has a dictionary of the plain
  // values alone, which does not show the page: the page is read again.
  const auto distinct = [](std::size_t length) {
    return strings_column(600, [length](int64_t row) {
      const std::string digits = std::to_string(row);
      const std::string value = "u" + std::string(4 - digits.size(), '0') + digits;
      return row == 49 ? value + std::string(length - value.size(), 'x') : value;
    });
  };
  const PageLayout limited{1 << 20, 300, false, false};
  const std::vector<Case> cases{
      {"no plain pages", thirteen_value_column(runs_of_indices(12, 2)), {1 << 20, 0, false, false}, false, "bb", "aa"},
      {"plain pages first", distinct(5), limited, true, "u0001", "u0000"},
      {"plain pages first, a last value of 300 bytes", distinct(300), limited, true, "u0001", "u0000"},
  };
  for (const Case& c : cases) {
    CAPTURE(c.name);
    const std::string path = (dir.path / (c.name + ".parquet")).string();
    write_pages(path, *arrow::Table::Make(arrow::schema({arrow::field("c", c.strings->type())}), {c.strings}),
                c.layout);
    {
      const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
      const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(0);
      REQUIRE(row_group->ColumnChunk(0)->total_compressed_size() < 64 * 1024);
    }
    if (c.plain_first) {
      REQUIRE(dictionary_page_count(path, 0, 0) == 50);
      plain_pages_first(path, 0);
      const std::vector<bool> plain = plain_data_pages(path, 0, 0);
      const std::vector<std::pair<int32_t, std::string>> contents = data_page_contents(path, 0, 0);
      int64_t plain_rows = 0;
      for (std::size_t page = 0; page < plain.size() && plain[page]; ++page) plain_rows += contents[page].first;
      REQUIRE(plain_rows == 550);
      REQUIRE(std::count(plain.begin(), plain.end(), true) < static_cast<std::ptrdiff_t>(plain.size()));
    } else {
      const std::vector<bool> plain = plain_data_pages(path, 0, 0);
      REQUIRE(std::count(plain.begin(), plain.end(), true) == 0);
    }
    const std::vector<std::string> written = page_values(path, 0);
    const std::string copy = (dir.path / (c.name + "-damaged.parquet")).string();
    write_contents(copy, file_contents(path));
    repeat_dictionary_value(copy, 0, 0, c.old_value, c.new_value);
    const std::string damaged = file_contents(copy);

    auto source = fft::open_source({path});
    auto readers = source->readers(1, nullptr);
    std::vector<std::string> read;
    std::size_t batches = 0;
    readers[0]->read_batches(source->plan_tasks()[0], 10, [&](fft::Batch batch) {
      if (batches++ == 0) write_contents(path, damaged);
      for (std::string& word : batch_words(batch)) read.push_back(std::move(word));
    });
    REQUIRE(batches == written.size() / 10);
    REQUIRE(read == written);
    // The copy now in its place is refused.
    REQUIRE_THROWS_WITH(fft::testing::read_task(*fft::open_source({path}), 0),
                        path + ": failed to read row group 0: column 'c' has a dictionary page that repeats a value");
  }
}

TEST_CASE("a dictionary page that ends before its values when it is read again is refused with its column named") {
  // Arrow's reader decodes a dictionary page whose last value runs past the
  // page's bytes as an error of its own, so the second read of a page finds
  // one only in a file that changed in between. Here the file is written over
  // in place after the first batch with a copy whose page states its last
  // value one byte longer. The chunk is smaller than the 64 KiB a reader
  // buffers, so the reading holds the original's bytes from its first batch
  // on, and only the second read of the page sees the copy. 600 distinct
  // values with a dictionary page limit of 300 bytes put the first 50 in the
  // page and the other 550 in plain pages, which are moved in front of the
  // pages of indices. Batches of 7 rows then come as two batches where the
  // plain rows end, and the first of them, of plain rows, does not show the
  // page, which is read again.
  TempDir dir;
  const std::shared_ptr<arrow::Array> strings = strings_column(600, [](int64_t row) {
    const std::string digits = std::to_string(row);
    return "u" + std::string(4 - digits.size(), '0') + digits;
  });
  const std::string path = (dir.path / "page.parquet").string();
  write_pages(path, *arrow::Table::Make(arrow::schema({arrow::field("c", strings->type())}), {strings}),
              {1 << 20, 300, false, false});
  REQUIRE(dictionary_page_count(path, 0, 0) == 50);
  plain_pages_first(path, 0);
  const std::string copy = (dir.path / "copy.parquet").string();
  write_contents(copy, file_contents(path));
  lengthen_last_dictionary_value(copy, 0, "u0049");
  const std::string damaged = file_contents(copy);
  // Read fresh, the copy is refused by Arrow's reader before the page could
  // be read again.
  REQUIRE_THROWS_WITH(
      fft::testing::read_task(*fft::open_source({copy}), 0),
      ContainsSubstring(copy + ": failed to read row group 0: ") && !ContainsSubstring("incomplete dictionary page"));
  for (const bool changed : {false, true}) {
    CAPTURE(changed);
    const std::string original = file_contents(path);
    auto source = fft::open_source({path});
    auto readers = source->readers(1, nullptr);
    std::size_t batches = 0;
    const auto read = [&] {
      readers[0]->read_batches(source->plan_tasks()[0], 7, [&](fft::Batch) {
        if (batches++ == 0) write_contents(path, changed ? damaged : original);
      });
    };
    if (!changed) {
      REQUIRE_NOTHROW(read());
      continue;
    }
    REQUIRE_THROWS_WITH(read(), path + ": failed to read row group 0: column 'c' has an incomplete dictionary page");
    REQUIRE(batches > 1);
  }
}

TEST_CASE("a chunk without plain pages has its pages of indices decoded by Arrow's reader alone") {
  // Until a plain page has gone to Arrow's reader, a batch's dictionary
  // holds only the values of the dictionary page, and the check of each
  // batch bounds its indices by them. A damaged index in a later page of
  // indices is refused by the batch that holds it, and the batches before it
  // arrive whole: the page is not decoded as it passes, nor read again by any
  // batch, as a copy whose dictionary page is zeros, written over the file
  // after the first batch, would show.
  TempDir dir;
  const std::string path = (dir.path / "strings.parquet").string();
  // 3,000 rows that cycle through the first 12 of the 13 values, but for row
  // 2,525, which holds the 13th, the page's last entry. The writer looks at
  // the size of a page every 50 rows, and ends one near every 400 bytes.
  std::vector<int32_t> indices;
  for (int32_t row = 0; row < 3000; ++row) indices.push_back(row == 2525 ? 12 : row % 12);
  const std::shared_ptr<arrow::Array> strings = thirteen_value_column(indices);
  write_pages(path, *arrow::Table::Make(arrow::schema({arrow::field("c", strings->type())}), {strings}),
              {1 << 20, 1 << 20, false, false});
  const std::vector<bool> plain = plain_data_pages(path, 0, 0);
  REQUIRE(plain.size() > 2);
  REQUIRE(std::count(plain.begin(), plain.end(), true) == 0);
  const std::vector<std::string> written = page_values(path, 0);
  REQUIRE(declare_dictionary_entries(path, 0, 0, [](int32_t entries) { return entries - 1; }) == 13);
  const std::string zeroed = zero_dictionary_page(path, 0);

  auto source = fft::open_source({path});
  auto readers = source->readers(1, nullptr);
  std::vector<std::string> read;
  std::size_t batches = 0;
  REQUIRE_THROWS_WITH(readers[0]->read_batches(source->plan_tasks()[0], 7,
                                               [&](fft::Batch batch) {
                                                 if (batches++ == 0) write_contents(path, zeroed);
                                                 for (std::string& word : batch_words(batch)) {
                                                   read.push_back(std::move(word));
                                                 }
                                               }),
                      path +
                          ": failed to read row group 0: column 'c' has a dictionary index outside its dictionary: "
                          "Index 12 out of bounds");
  // Rows 0 to 2,519 in 360 batches of 7; the next holds row 2,525.
  REQUIRE(batches == 360);
  REQUIRE(read == std::vector<std::string>(written.begin(), written.begin() + 2520));
}

TEST_CASE("the pages of indices before a chunk's first plain page are read again once, and no other page is") {
  // The first batch after a chunk's first plain page reads the chunk's pages
  // of indices before it again, to bound them; no later batch does, and
  // neither the dictionary page before them nor the plain page after them is
  // read again. Here a copy of the file with one page zeroed, header and
  // values, is written over it during the read. The chunk is smaller than
  // the 64 KiB a reader buffers, so the reading holds the original's bytes
  // from its first batch on, and only a second read of the pages sees the
  // copy. With the first page of indices zeroed after the first batch, the
  // batch that holds the first plain row fails on the copy; zeroed after
  // that batch, the reading goes on to the end. With the dictionary page or
  // the first plain page zeroed after the first batch, the reading goes on
  // to the end.
  TempDir dir;
  const std::string path = (dir.path / "strings.parquet").string();
  // 600 values, each its own: the dictionary page holds the first 50 or so,
  // pages of indices hold their rows, and plain pages hold the rest.
  const std::shared_ptr<arrow::Array> strings = strings_column(600, [](int64_t row) {
    const std::string digits = std::to_string(row);
    return "u" + std::string(4 - digits.size(), '0') + digits;
  });
  write_pages(path, *arrow::Table::Make(arrow::schema({arrow::field("c", strings->type())}), {strings}),
              {1 << 20, 300, false, false});
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(0);
    REQUIRE(row_group->ColumnChunk(0)->total_compressed_size() < 64 * 1024);
  }
  const std::vector<bool> plain = plain_data_pages(path, 0, 0);
  REQUIRE(plain.front() == false);
  REQUIRE(plain.back() == true);
  const auto plain_page = static_cast<std::size_t>(std::find(plain.begin(), plain.end(), true) - plain.begin());
  // The first row of the first plain page.
  int64_t first_plain = 0;
  const std::vector<std::pair<int32_t, std::string>> contents = data_page_contents(path, 0, 0);
  for (std::size_t page = 0; page < plain_page; ++page) first_plain += contents[page].first;
  REQUIRE(first_plain > 7);
  const std::vector<std::string> written = page_values(path, 0);
  const std::string original = file_contents(path);
  const std::string no_dictionary = zero_dictionary_page(path, 0);
  const std::string no_indices = zero_data_page(path, 0, 0);
  const std::string no_plain = zero_data_page(path, 0, plain_page);

  // Reads the file 7 rows a batch into `read`, writes `copy` over it after
  // the first batch that ends past row `over`, and counts the batches read
  // after that in `batches_after`.
  const auto read_over = [&](const std::string& copy, int64_t over, std::vector<std::string>& read,
                             std::size_t& batches_after) {
    write_contents(path, original);
    auto source = fft::open_source({path});
    auto readers = source->readers(1, nullptr);
    bool written_over = false;
    readers[0]->read_batches(source->plan_tasks()[0], 7, [&](fft::Batch batch) {
      if (written_over) ++batches_after;
      for (std::string& word : batch_words(batch)) read.push_back(std::move(word));
      if (!written_over && std::cmp_greater(read.size(), over)) {
        write_contents(path, copy);
        written_over = true;
      }
    });
    REQUIRE(written_over);
  };
  std::vector<std::string> read;
  std::size_t batches_after = 0;
  REQUIRE_THROWS_WITH(read_over(no_indices, 0, read, batches_after),
                      StartsWith(path + ": failed to read row group 0: "));
  REQUIRE(std::cmp_less_equal(read.size(), first_plain));
  REQUIRE(std::cmp_greater(read.size() + 7, first_plain));
  REQUIRE(std::equal(read.begin(), read.end(), written.begin()));
  for (const auto& [zeroed, copy, over] : {std::tuple{"first page of indices", &no_indices, first_plain},
                                           std::tuple{"dictionary page", &no_dictionary, int64_t{0}},
                                           std::tuple{"first plain page", &no_plain, int64_t{0}}}) {
    CAPTURE(zeroed, over);
    read.clear();
    batches_after = 0;
    read_over(*copy, over, read, batches_after);
    REQUIRE(batches_after > 10);
    REQUIRE(read == written);
    // The copy now in its place cannot be read.
    REQUIRE_THROWS_AS(fft::testing::read_task(*fft::open_source({path}), 0), fft::Error);
  }
}

namespace {

// The zigzag varint of `value`, as Thrift's compact encoding stores an i32
// or an i64.
std::string zigzag_varint(int64_t value) {
  REQUIRE(value >= 0);
  std::string out;
  for (auto rest = static_cast<uint64_t>(value) << 1; out.empty() || rest != 0; rest >>= 7) {
    out.push_back(static_cast<char>((rest & 0x7fu) | (rest > 0x7fu ? 0x80u : 0u)));
  }
  return out;
}

// A field of a page header: where its varint starts in the file, how many
// bytes it takes, and the value it holds.
struct HeaderField {
  std::size_t at;
  std::size_t length;
  int64_t value;
};

// Field `field` of the page header at `header` in `bytes`: 2 for the page's
// uncompressed size, 3 for its compressed size. Arrow's writer opens a page
// header with fields 1 (the type), 2 and 3, each an i32 (0x15) that holds a
// zigzag varint.
HeaderField page_header_field(const std::string& bytes, std::size_t header, int field) {
  std::size_t at = header;
  for (int id = 1;; ++id) {
    REQUIRE(id <= 3);
    REQUIRE(bytes.at(at) == '\x15');
    uint64_t zigzag = 0;
    std::size_t length = 0;
    for (int shift = 0;; shift += 7) {
      const auto byte = static_cast<uint8_t>(bytes.at(at + 1 + length++));
      zigzag |= static_cast<uint64_t>(byte & 0x7fu) << shift;
      if ((byte & 0x80u) == 0) break;
    }
    if (id == field) return {at + 1, length, static_cast<int64_t>(zigzag >> 1)};
    at += 1 + length;
  }
}

// Rewrites field `field` (see page_header_field) of the page header at
// `header` in the file at `path` to the largest value that takes as many
// bytes, and returns the field as it was and the value it now states. A
// varint of n bytes holds a zigzag value below 2^(7n), so a value below
// 2^(7n - 1).
std::pair<HeaderField, int64_t> restate_page(const std::string& path, std::size_t header, int field) {
  std::string bytes = file_contents(path);
  const HeaderField old = page_header_field(bytes, header, field);
  const int64_t stated = (int64_t{1} << (7 * old.length - 1)) - 1;
  const std::string fresh = zigzag_varint(stated);
  REQUIRE(fresh.size() == old.length);
  bytes.replace(old.at, old.length, fresh);
  write_contents(path, bytes);
  return {old, stated};
}

// Where the pages of column chunk (`group`, `leaf`) of the file at `path`
// lie: the header of its dictionary page, of its first and of its last data
// page, and the end of the chunk, which is where the last data page ends.
struct ChunkPlace {
  std::size_t dictionary;
  std::size_t first_data;
  std::size_t last_data;
  std::size_t end;
  int64_t uncompressed;  // the footer's total_uncompressed_size
};

ChunkPlace chunk_place(const std::string& path, int group, int leaf) {
  const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
  const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(group);
  const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(leaf);
  REQUIRE(chunk->has_dictionary_page());
  const std::shared_ptr<parquet::PageIndexReader> index = file->GetPageIndexReader();
  const std::shared_ptr<parquet::RowGroupPageIndexReader> group_index = index->RowGroup(group);
  const std::vector<parquet::PageLocation> locations = group_index->GetOffsetIndex(leaf)->page_locations();
  ChunkPlace place{};
  place.dictionary = static_cast<std::size_t>(chunk->dictionary_page_offset());
  place.first_data = static_cast<std::size_t>(chunk->data_page_offset());
  place.last_data = static_cast<std::size_t>(locations.back().offset);
  place.end = place.dictionary + static_cast<std::size_t>(chunk->total_compressed_size());
  place.uncompressed = chunk->total_uncompressed_size();
  REQUIRE(static_cast<std::size_t>(locations.front().offset) == place.first_data);
  // A location's compressed size counts the page's header.
  REQUIRE(place.last_data + static_cast<std::size_t>(locations.back().compressed_page_size) == place.end);
  return place;
}

// `rows` strings, each one of 13 words of 12 letters, drawn at random so that
// no codec shrinks the pages much, or with `cycling` the words in turn, which
// gives pages of indices that a codec shrinks and that are no runs.
std::shared_ptr<arrow::Array> random_words(int64_t rows, uint64_t seed, bool cycling = false) {
  uint64_t state = seed;
  const auto next = [&state](uint64_t below) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (state >> 33) % below;
  };
  std::vector<std::string> words(13);
  for (std::string& word : words) {
    for (int letter = 0; letter < 12; ++letter) word.push_back(static_cast<char>('a' + next(26)));
  }
  std::vector<std::optional<std::string>> values;
  for (int64_t row = 0; row < rows; ++row) {
    values.emplace_back(words[cycling ? static_cast<std::size_t>(row % 13) : next(13)]);
  }
  return utf8_column(values);
}

// `rows` integers drawn at random from 0 to 6.
std::shared_ptr<arrow::Array> random_sevens(int64_t rows, uint64_t seed) {
  std::vector<std::optional<int64_t>> values;
  uint64_t state = seed;
  for (int64_t row = 0; row < rows; ++row) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    values.emplace_back(static_cast<int64_t>((state >> 33) % 7));
  }
  return numeric_column<arrow::Int64Type>(values);
}

// The columns a page size test damages: 400 rows of strings, of integers, of
// lists and of fixed-size lists of two strings, or of the seven values of
// random_sevens as an i32, float, double, fixed_size_binary(5) or timestamp
// column. A "cycling" kind takes its strings in turn.
std::shared_ptr<arrow::Array> sized_column(const std::string& kind) {
  const bool cycling = kind.starts_with("cycling ");
  if (kind == "i64") return random_sevens(400, 3);
  if (kind == "i32" || kind == "f32" || kind == "f64" || kind == "fixed_size_binary" || kind == "timestamp") {
    const auto sevens = std::static_pointer_cast<arrow::Int64Array>(random_sevens(400, 3));
    std::vector<std::optional<int32_t>> i32;
    std::vector<std::optional<float>> f32;
    std::vector<std::optional<double>> f64;
    arrow::FixedSizeBinaryBuilder bytes(arrow::fixed_size_binary(5));
    arrow::TimestampBuilder stamps(arrow::timestamp(arrow::TimeUnit::MICRO), arrow::default_memory_pool());
    for (int64_t row = 0; row < sevens->length(); ++row) {
      const int64_t value = sevens->Value(row);
      i32.emplace_back(static_cast<int32_t>(value));
      f32.emplace_back(static_cast<float>(value));
      f64.emplace_back(static_cast<double>(value));
      REQUIRE(bytes.Append(std::string(5, static_cast<char>('a' + value))).ok());
      REQUIRE(stamps.Append(value).ok());
    }
    if (kind == "i32") return numeric_column<arrow::Int32Type>(i32);
    if (kind == "f32") return numeric_column<arrow::FloatType>(f32);
    if (kind == "f64") return numeric_column<arrow::DoubleType>(f64);
    return (kind == "timestamp" ? stamps.Finish() : bytes.Finish()).ValueOrDie();
  }
  if (kind == "string" || kind == "cycling string") return random_words(400, 5, cycling);
  const std::shared_ptr<arrow::Array> words = random_words(800, 7, cycling);
  if (kind == "fixed_size_list") return arrow::FixedSizeListArray::FromArrays(words, 2).ValueOrDie();
  REQUIRE((kind == "list" || kind == "cycling list"));
  std::vector<std::optional<int32_t>> offsets;
  for (int32_t offset = 0; offset <= 800; offset += 2) offsets.emplace_back(offset);
  return arrow::ListArray::FromArrays(*numeric_column<arrow::Int32Type>(offsets), *words).ValueOrDie();
}

// Writes `column` as 'c' after a clean column 'before', so that 'c' is leaf
// 1, as write_pages writes, in one row group; `int96` and `format_1_0` are
// as write_pages takes them.
std::string write_sized(const TempDir& dir, const std::string& name, const std::shared_ptr<arrow::Array>& column,
                        bool data_page_v2, parquet::Compression::type compression, bool int96 = false,
                        bool format_1_0 = false) {
  std::vector<std::optional<int64_t>> numbers;
  for (int64_t row = 0; row < column->length(); ++row) numbers.emplace_back(row);
  const auto table =
      arrow::Table::Make(arrow::schema({arrow::field("before", arrow::int64()), arrow::field("c", column->type())}),
                         {numeric_column<arrow::Int64Type>(numbers), column});
  const std::string path = (dir.path / (name + ".parquet")).string();
  write_pages(path, *table, {1 << 20, 0, data_page_v2, true}, compression, int96, format_1_0);
  return path;
}

// Reads every row group of the file at `path` 7 rows a batch, every column
// or 'c' alone, and returns the batches' columns 'c'.
std::vector<std::shared_ptr<arrow::Array>> read_c(const std::string& path, bool alone) {
  const std::vector<std::string> only_c{"c"};
  auto source = fft::open_source({path});
  auto readers = source->readers(1, alone ? &only_c : nullptr);
  std::vector<std::shared_ptr<arrow::Array>> out;
  for (const fft::Task& task : source->plan_tasks()) {
    readers[0]->read_batches(task, 7, [&](fft::Batch batch) {
      const auto name = std::find(batch.names.begin(), batch.names.end(), "c");
      REQUIRE(name != batch.names.end());
      out.push_back(batch.cols[static_cast<std::size_t>(name - batch.names.begin())]);
    });
  }
  return out;
}

// Whether two reads of 'c' hold the same arrays.
bool same_arrays(const std::vector<std::shared_ptr<arrow::Array>>& left,
                 const std::vector<std::shared_ptr<arrow::Array>>& right) {
  return left.size() == right.size() &&
         std::equal(left.begin(), left.end(), right.begin(), [](auto& a, auto& b) { return a->Equals(*b); });
}

}  // namespace

TEST_CASE("a file whose pages of indices change before they are read again is refused, naming the column") {
  // The first batch after a chunk's first plain page reads the chunk's pages
  // of indices before that page again, to bound them. A read that finds
  // fewer of them than the first read passed means the file changed in
  // between, and the file is refused; an error of Arrow's reader in that
  // read names the column, as one in the first read does. Here a copy is
  // written over the file in place after the first batch. The chunk is
  // smaller than the 64 KiB a reader buffers, so the reading holds the
  // original's bytes from its first batch on, and only the second read sees
  // the copy.
  TempDir dir;
  const std::string path = (dir.path / "strings.parquet").string();
  // 1,000 rows that go through 30 values, then 600 values each its own: the
  // dictionary page holds the 30 and a few dozen of the others, several
  // pages of indices hold their rows, and plain pages hold the rest.
  const std::shared_ptr<arrow::Array> strings = strings_column(1600, [](int64_t row) {
    const std::string digits = std::to_string(row);
    return row < 1000 ? "c" + std::to_string(row * 7 % 30) : "u" + std::string(4 - digits.size(), '0') + digits;
  });
  write_pages(path, *arrow::Table::Make(arrow::schema({arrow::field("c", strings->type())}), {strings}),
              {1 << 20, 300, false, false});
  std::vector<parquet::PageLocation> locations;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(path);
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(0);
    REQUIRE(row_group->ColumnChunk(0)->total_compressed_size() < 64 * 1024);
    locations = file->GetPageIndexReader()->RowGroup(0)->GetOffsetIndex(0)->page_locations();
  }
  const std::vector<bool> plain = plain_data_pages(path, 0, 0);
  const auto plain_page = static_cast<std::size_t>(std::find(plain.begin(), plain.end(), true) - plain.begin());
  REQUIRE(plain_page > 1);
  REQUIRE(plain_page < plain.size());
  int64_t first_plain = 0;
  const std::vector<std::pair<int32_t, std::string>> contents = data_page_contents(path, 0, 0);
  for (std::size_t page = 0; page < plain_page; ++page) first_plain += contents[page].first;
  REQUIRE(first_plain > 7);
  const std::vector<std::string> written = page_values(path, 0);
  const std::string original = file_contents(path);

  const std::string changed = path +
                              ": failed to read row group 0: column 'c' has fewer pages of indices than when it "
                              "was first read: the file changed while it was read";
  // Copies with fewer pages of indices in front of the first plain page: an
  // empty file; the file cut after its first page of indices; the file cut
  // before its last page of indices, one page short; and a valid file, the
  // same with its plain pages in front of its pages of indices.
  const std::string plain_first = (dir.path / "plain-first.parquet").string();
  write_contents(plain_first, original);
  plain_pages_first(plain_first, 0);
  REQUIRE(plain_data_pages(plain_first, 0, 0).front());
  // A copy whose first page of indices states more bytes than the chunk
  // has left after its header, which Arrow's page reader refuses.
  const std::string restated = (dir.path / "restated.parquet").string();
  write_contents(restated, original);
  const ChunkPlace place = chunk_place(path, 0, 0);
  const auto [old, stated] = restate_page(restated, place.first_data, 3);
  const std::size_t left = place.end - (place.first_data + static_cast<std::size_t>(locations[0].compressed_page_size) -
                                        static_cast<std::size_t>(old.value));
  const std::vector<std::tuple<std::string, std::string, std::string>> copies{
      {"an empty file", "", changed},
      {"the file cut after its first page of indices",
       original.substr(0, static_cast<std::size_t>(locations[1].offset)), changed},
      {"the file cut before its last page of indices",
       original.substr(0, static_cast<std::size_t>(locations[plain_page - 1].offset)), changed},
      {"its plain pages first", file_contents(plain_first), changed},
      {"its first page of indices states more bytes than the chunk holds", file_contents(restated),
       path + ": failed to read row group 0: column 'c' cannot be decoded: Invalid: a page states " +
           std::to_string(stated) + " bytes where its column chunk has " + std::to_string(left) + " left"},
  };
  for (const auto& [name, copy, message] : copies) {
    CAPTURE(name);
    write_contents(path, original);
    auto source = fft::open_source({path});
    auto readers = source->readers(1, nullptr);
    std::vector<std::string> read;
    std::size_t batches = 0;
    REQUIRE_THROWS_WITH(readers[0]->read_batches(source->plan_tasks()[0], 7,
                                                 [&](fft::Batch batch) {
                                                   if (batches++ == 0) write_contents(path, copy);
                                                   for (std::string& word : batch_words(batch)) {
                                                     read.push_back(std::move(word));
                                                   }
                                                 }),
                        message);
    // The batch that holds the first plain row reads the pages again.
    REQUIRE(std::cmp_less_equal(read.size(), first_plain));
    REQUIRE(std::cmp_greater(read.size() + 7, first_plain));
    REQUIRE(std::equal(read.begin(), read.end(), written.begin()));
  }
}

TEST_CASE("a page that states more bytes than its column chunk has left is refused") {
  // REGRESSION: such a page is refused before its bytes are requested, and
  // the error gives the bytes the page states and the bytes its chunk has
  // left; test_transform_memory.py checks the peak memory. Arrow's page
  // reader asks for the bytes a page's header states before it reads them,
  // and a header that stated more than its chunk held used to make the
  // reader request them all, up to 2 GiB, before Arrow refused the page.
  TempDir dir;
  struct Case {
    std::string name;
    std::string kind;  // of sized_column
    bool dictionary;   // the dictionary page, else the last data page
    bool data_page_v2;
    parquet::Compression::type compression;
  };
  const auto none = parquet::Compression::UNCOMPRESSED;
  const std::vector<Case> cases{
      {"string, dictionary page", "string", true, false, none},
      {"string, data page", "string", false, false, none},
      {"string, dictionary page, Snappy", "string", true, false, parquet::Compression::SNAPPY},
      {"string, data page v2, Zstd", "string", false, true, parquet::Compression::ZSTD},
      {"i64, data page", "i64", false, false, none},
      {"list, dictionary page", "list", true, false, none},
      {"list, data page v2, Snappy", "list", false, true, parquet::Compression::SNAPPY},
      {"fixed_size_list, data page", "fixed_size_list", false, false, none},
  };
  for (const Case& c : cases) {
    CAPTURE(c.name);
    const std::string clean = write_sized(dir, c.name, sized_column(c.kind), c.data_page_v2, c.compression);
    const std::string damaged = (dir.path / (c.name + "-damaged.parquet")).string();
    write_contents(damaged, file_contents(clean));
    const ChunkPlace place = chunk_place(clean, 0, 1);
    const auto [old, stated] = restate_page(damaged, c.dictionary ? place.dictionary : place.last_data, 3);
    // The bytes after the page's header: the page and the data pages after
    // a dictionary page, whose body ends where the first data page starts.
    const auto size = static_cast<std::size_t>(old.value);
    const std::size_t left = c.dictionary ? place.end - (place.first_data - size) : size;
    REQUIRE(stated > static_cast<int64_t>(left));
    for (const bool alone : {false, true}) {
      CAPTURE(alone);
      REQUIRE(read_c(clean, alone).size() == 58);
      REQUIRE_THROWS_WITH(read_c(damaged, alone), damaged +
                                                      ": failed to read row group 0: column 'c' cannot be decoded: "
                                                      "Invalid: a page states " +
                                                      std::to_string(stated) + " bytes where its column chunk has " +
                                                      std::to_string(left) + " left");
    }
  }
}

TEST_CASE("a dictionary page that states more values than its bytes hold is refused before it is decoded") {
  // REGRESSION: such a page is refused before Arrow decodes it. Arrow sizes
  // the array it decodes a dictionary page into by the count of values the
  // page's header states, and used to request that array before it ran out
  // of bytes. A PLAIN string takes at least the 4 bytes of its length, and
  // a value of a fixed width its width: 4 bytes for an i32 or a float, 8 for
  // an i64 or a double, 12 for a timestamp stored as INT96 and 5 for a
  // fixed_size_binary(5). A file in format 1.0 marks its dictionary pages
  // PLAIN_DICTIONARY, which Arrow decodes as PLAIN.
  TempDir dir;
  struct Case {
    std::string kind;  // of sized_column
    int64_t bits;      // the fewest bits a value takes
    bool format_1_0;
  };
  const std::vector<Case> cases{
      {"string", 32, false}, {"list", 32, false},      {"fixed_size_list", 32, false},
      {"i64", 64, false},    {"i32", 32, false},       {"f32", 32, false},
      {"f64", 64, false},    {"timestamp", 96, false}, {"fixed_size_binary", 40, false},
      {"string", 32, true},  {"i64", 64, true},
  };
  for (const Case& c : cases) {
    const std::string name = c.kind + (c.format_1_0 ? ", format 1.0" : "");
    CAPTURE(name);
    const std::string clean = write_sized(dir, name, sized_column(c.kind), false, parquet::Compression::UNCOMPRESSED,
                                          c.kind == "timestamp", c.format_1_0);
    {
      const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(clean);
      const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(0);
      const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(1);
      const std::vector<parquet::PageEncodingStats>& pages = chunk->encoding_stats();
      const auto dictionary = std::ranges::find_if(pages, [](const parquet::PageEncodingStats& page) {
        return page.page_type == parquet::PageType::DICTIONARY_PAGE;
      });
      REQUIRE(dictionary != pages.end());
      REQUIRE(dictionary->encoding == (c.format_1_0 ? parquet::Encoding::PLAIN_DICTIONARY : parquet::Encoding::PLAIN));
    }
    const std::string damaged = (dir.path / (name + "-damaged.parquet")).string();
    write_contents(damaged, file_contents(clean));
    const int32_t declared = declare_dictionary_entries(damaged, 0, 1, [](int32_t) { return 63; });
    // The page's bytes, which hold its values one after the other.
    const int64_t bytes = page_header_field(file_contents(clean), chunk_place(clean, 0, 1).dictionary, 2).value;
    const int64_t most = bytes * 8 / c.bits;
    REQUIRE(declared <= most);
    REQUIRE(most < 63);
    // The 7 values of a fixed width fill their page.
    if (c.kind != "string" && c.kind != "list" && c.kind != "fixed_size_list") REQUIRE(declared == most);
    for (const bool alone : {false, true}) {
      CAPTURE(alone);
      REQUIRE(read_c(clean, alone).size() == 58);
      REQUIRE_THROWS_WITH(read_c(damaged, alone),
                          damaged +
                              ": failed to read row group 0: column 'c' cannot be decoded: Invalid: a dictionary page "
                              "states 63 values where its " +
                              std::to_string(bytes) + " bytes hold at most " + std::to_string(most));
    }
  }
}

namespace {

// Writes `table` to `path` in one row group, without statistics, with a page
// index and with `compression`, as the writer `created_by` names writes it.
void write_as(const std::string& path, const arrow::Table& table, const std::string& created_by,
              parquet::Compression::type compression, bool data_page_v2) {
  parquet::WriterProperties::Builder properties;
  properties.created_by(created_by)
      ->compression(compression)
      ->disable_statistics()
      ->set_size_statistics_level(parquet::SizeStatisticsLevel::None)
      ->enable_write_page_index()
      ->data_page_version(data_page_v2 ? parquet::ParquetDataPageVersion::V2 : parquet::ParquetDataPageVersion::V1);
  auto output = arrow::io::FileOutputStream::Open(path);
  REQUIRE(output.ok());
  REQUIRE(parquet::arrow::WriteTable(table, arrow::default_memory_pool(), *output, 1 << 20, properties.build()).ok());
  REQUIRE((*output)->Close().ok());
}

// A table of a clean column 'before' and a column 'c' of `rows` strings.
std::shared_ptr<arrow::Table> words_table(int64_t rows, bool cycling) {
  std::vector<std::optional<int64_t>> numbers;
  for (int64_t row = 0; row < rows; ++row) numbers.emplace_back(row);
  return arrow::Table::Make(arrow::schema({arrow::field("before", arrow::int64()), arrow::field("c", arrow::utf8())}),
                            {numeric_column<arrow::Int64Type>(numbers), random_words(rows, 11, cycling)});
}

// Replaces, in the footer of the file at `path`, the varint of the i64 field
// that follows one holding `before` and holds `value`, with that of `fresh`,
// and corrects the footer's length. In Thrift's compact encoding a field
// that follows the one before it is a byte 0x16 for an i64, then a zigzag
// varint: so are a row group's total_byte_size and num_rows, and a column
// chunk's num_values, total_uncompressed_size and total_compressed_size.
void restate_footer(const std::string& path, int64_t before, int64_t value, int64_t fresh) {
  std::string bytes = file_contents(path);
  const std::string field = '\x16' + zigzag_varint(before) + '\x16' + zigzag_varint(value);
  const std::size_t at = bytes.find(field);
  REQUIRE(at != std::string::npos);
  REQUIRE(bytes.find(field, at + 1) == std::string::npos);
  // The footer's length, 4 little-endian bytes before the closing PAR1.
  uint32_t footer = 0;
  std::memcpy(&footer, bytes.data() + bytes.size() - 8, 4);
  REQUIRE(at >= bytes.size() - 8 - footer);
  const std::size_t length = zigzag_varint(value).size();
  const std::string varint = zigzag_varint(fresh);
  bytes.replace(at + field.size() - length, length, varint);
  footer = static_cast<uint32_t>(footer + varint.size() - length);
  std::memcpy(bytes.data() + bytes.size() - 8, &footer, 4);
  write_contents(path, bytes);
}

}  // namespace

TEST_CASE("a row group whose pages hold fewer rows than its footer states is refused with both counts") {
  // REGRESSION: the error names the file, the row group, the rows read and
  // the rows the footer states. It used to say that the input changed while
  // it was read, and name neither.
  TempDir dir;
  // Row groups of 300 and 250 rows.
  const std::string clean = (dir.path / "clean.parquet").string();
  write_pages(clean, *words_table(550, false), {300, 0, false, false});
  const std::vector<int64_t> held{300, 250};
  const std::vector<std::string> only_c{"c"};
  for (const int group : {0, 1}) {
    const auto at = static_cast<std::size_t>(group);
    for (const int64_t rows : {held[at] + 1, held[at] - 1}) {
      CAPTURE(group, rows);
      const std::string damaged = (dir.path / ("damaged-" + std::to_string(group) + ".parquet")).string();
      write_contents(damaged, file_contents(clean));
      {
        const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(damaged);
        const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(group);
        REQUIRE(row_group->num_rows() == held[at]);
        restate_footer(damaged, row_group->total_byte_size(), held[at], rows);
      }
      for (const bool alone : {false, true}) {
        CAPTURE(alone);
        auto source = fft::open_source({damaged});
        REQUIRE(source->task_rows()[at] == rows);
        auto readers = source->readers(1, alone ? &only_c : nullptr);
        int64_t read = 0;
        const auto count = [&](fft::Batch batch) { read += batch.rows; };
        if (rows > held[at]) {
          REQUIRE_THROWS_WITH(readers[0]->read_batches(source->plan_tasks()[at], 7, count),
                              damaged + ": failed to read row group " + std::to_string(group) +
                                  ": the columns read hold " + std::to_string(held[at]) +
                                  " rows where the footer states " + std::to_string(rows));
          // Each row the pages hold is handed on before the refusal.
          REQUIRE(read == held[at]);
        } else {
          // Arrow's reader stops at the rows the footer states.
          readers[0]->read_batches(source->plan_tasks()[at], 7, count);
          REQUIRE(read == rows);
        }
        read = 0;
        readers[0]->read_batches(source->plan_tasks()[1 - at], 7, count);
        REQUIRE(read == held[1 - at]);
      }
    }
  }
  // A row group whose pages hold no row is refused before it gives a batch.
  const std::string empty = (dir.path / "empty.parquet").string();
  write_pages(empty, *words_table(0, false), {300, 0, false, false});
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(empty);
    REQUIRE(file->metadata()->num_row_groups() == 1);
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(0);
    REQUIRE(row_group->num_rows() == 0);
    restate_footer(empty, row_group->total_byte_size(), 0, 5);
  }
  for (const bool alone : {false, true}) {
    CAPTURE(alone);
    auto source = fft::open_source({empty});
    auto readers = source->readers(1, alone ? &only_c : nullptr);
    int64_t batches = 0;
    REQUIRE_THROWS_WITH(readers[0]->read_batches(source->plan_tasks()[0], 7, [&](fft::Batch) { ++batches; }),
                        empty + ": failed to read row group 0: the columns read hold 0 rows where the footer states 5");
    REQUIRE(batches == 0);
  }
}

TEST_CASE("a column chunk whose size leaves out its dictionary page header is read as Arrow reads it") {
  // parquet-mr 1.2.8 and earlier wrote such sizes. For a file such a writer
  // wrote, Arrow reads up to 100 bytes past the column chunk the footer
  // states, so the chunk's last page is whole; for any other, the last page
  // is refused.
  TempDir dir;
  for (const std::string writer : {"parquet-mr version 1.2.8 (build 0)", "parquet-mr version 1.2.9 (build 0)"}) {
    CAPTURE(writer);
    const std::string clean = (dir.path / "clean.parquet").string();
    write_as(clean, *words_table(400, false), writer, parquet::Compression::UNCOMPRESSED, false);
    const std::string damaged = (dir.path / "damaged.parquet").string();
    write_contents(damaged, file_contents(clean));
    const ChunkPlace place = chunk_place(clean, 0, 1);
    const HeaderField body = page_header_field(file_contents(clean), place.dictionary, 3);
    const auto header = static_cast<int64_t>(place.first_data - place.dictionary) - body.value;
    const auto size = static_cast<int64_t>(place.end - place.dictionary);
    restate_footer(damaged, place.uncompressed, size, size - header);
    const int64_t last = page_header_field(file_contents(clean), place.last_data, 3).value;
    for (const bool alone : {false, true}) {
      CAPTURE(alone);
      const std::vector<std::shared_ptr<arrow::Array>> written = read_c(clean, alone);
      REQUIRE(written.size() == 58);
      if (writer.find("1.2.8") != std::string::npos) {
        REQUIRE(same_arrays(read_c(damaged, alone), written));
      } else {
        REQUIRE_THROWS_WITH(read_c(damaged, alone),
                            damaged +
                                ": failed to read row group 0: column 'c' cannot be decoded: Invalid: a page "
                                "states " +
                                std::to_string(last) + " bytes where its column chunk has " +
                                std::to_string(last - header) + " left");
      }
    }
  }
}

TEST_CASE("a compressed column chunk whose footer states fewer bytes uncompressed than a page holds is read") {
  // Arrow's page reader sizes the buffer it decompresses a page into by the
  // page's header, and does not read the footer's total_uncompressed_size.
  // A chunk whose footer states 0 there, or the chunk's compressed size,
  // reads as its pages hold it, as pyarrow reads it.
  TempDir dir;
  struct Case {
    std::string name;
    bool data_page_v2;
    parquet::Compression::type compression;
  };
  const std::vector<Case> cases{
      {"Snappy", false, parquet::Compression::SNAPPY}, {"Zstd, data page v2", true, parquet::Compression::ZSTD},
      {"Gzip", false, parquet::Compression::GZIP},     {"Brotli", false, parquet::Compression::BROTLI},
      {"LZ4", false, parquet::Compression::LZ4},
  };
  for (const Case& c : cases) {
    CAPTURE(c.name);
    // Strings taken in turn: a codec shrinks their page of indices so far
    // that the whole chunk takes fewer bytes compressed than that page holds
    // uncompressed.
    const std::string clean = (dir.path / (c.name + ".parquet")).string();
    write_pages(clean, *words_table(2000, true), {1 << 20, 0, c.data_page_v2, false}, c.compression);
    const ChunkPlace place = chunk_place(clean, 0, 1);
    REQUIRE(place.first_data == place.last_data);
    const int64_t page = page_header_field(file_contents(clean), place.last_data, 2).value;
    const auto compressed = static_cast<int64_t>(place.end - place.dictionary);
    for (const int64_t stated : {int64_t{0}, compressed}) {
      CAPTURE(stated);
      REQUIRE(stated < page);
      const std::string damaged = (dir.path / (c.name + "-" + std::to_string(stated) + ".parquet")).string();
      write_contents(damaged, file_contents(clean));
      // A column chunk's num_values comes before its total_uncompressed_size.
      restate_footer(damaged, 2000, place.uncompressed, stated);
      for (const bool alone : {false, true}) {
        CAPTURE(alone);
        const std::vector<std::shared_ptr<arrow::Array>> written = read_c(clean, alone);
        REQUIRE(written.size() == 286);
        REQUIRE(same_arrays(read_c(damaged, alone), written));
      }
    }
  }
}

TEST_CASE("a column chunk that the footer places past the end of the file is refused as Arrow refuses it") {
  TempDir dir;
  const std::string clean = (dir.path / "clean.parquet").string();
  write_pages(clean, *words_table(400, false), {1 << 20, 0, false, false});
  const std::string damaged = (dir.path / "damaged.parquet").string();
  write_contents(damaged, file_contents(clean));
  int64_t uncompressed = 0;
  int64_t size = 0;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(clean);
    const std::unique_ptr<parquet::RowGroupMetaData> row_group = file->metadata()->RowGroup(0);
    const std::unique_ptr<parquet::ColumnChunkMetaData> chunk = row_group->ColumnChunk(1);
    uncompressed = chunk->total_uncompressed_size();
    size = chunk->total_compressed_size();
  }
  // The largest size whose varint takes as many bytes (see restate_page).
  const int64_t stated = (int64_t{1} << (7 * zigzag_varint(size).size() - 1)) - 1;
  REQUIRE(stated > static_cast<int64_t>(file_contents(clean).size()));
  restate_footer(damaged, uncompressed, size, stated);
  for (const bool alone : {false, true}) {
    CAPTURE(alone);
    REQUIRE(read_c(clean, alone).size() == 58);
    REQUIRE_THROWS_WITH(read_c(damaged, alone),
                        damaged + ": failed to read row group 0: IOError: Invalid column metadata (corrupt file?)");
  }
}

TEST_CASE("a column chunk that the footer marks as encrypted is refused as Arrow refuses it") {
  // Arrow's reader refuses such a chunk, without the key, before it reads a
  // page. The file's pages are plaintext, so a reader that read them would
  // decode them.
  TempDir dir;
  const std::string clean = (dir.path / "clean.parquet").string();
  write_pages(clean, *words_table(400, false), {1 << 20, 0, false, false});
  std::optional<parquet::IndexLocation> index;
  {
    const std::unique_ptr<parquet::ParquetFileReader> file = parquet::ParquetFileReader::OpenFile(clean);
    index = file->metadata()->RowGroup(0)->ColumnChunk(1)->GetOffsetIndexLocation();
  }
  REQUIRE(index.has_value());
  // A column chunk with an offset index and no column index ends with the
  // index's offset (field 4, an i64: 0x16) and length (field 5, an i32:
  // 0x15), then a 0 byte. Its crypto_metadata (field 8, a struct: 0x3c) is a
  // union whose ENCRYPTION_WITH_FOOTER_KEY (field 1, a struct: 0x1c) is empty.
  std::string bytes = file_contents(clean);
  const std::string end = '\x16' + zigzag_varint(index->offset) + '\x15' + zigzag_varint(index->length) + '\0';
  const std::size_t at = bytes.find(end);
  REQUIRE(at != std::string::npos);
  REQUIRE(bytes.find(end, at + 1) == std::string::npos);
  bytes.insert(at + end.size() - 1, std::string("\x3c\x1c\0\0", 4));
  // The footer's length, 4 little-endian bytes before the closing PAR1.
  uint32_t footer = 0;
  std::memcpy(&footer, bytes.data() + bytes.size() - 8, 4);
  footer += 4;
  std::memcpy(bytes.data() + bytes.size() - 8, &footer, 4);
  const std::string marked = (dir.path / "marked.parquet").string();
  write_contents(marked, bytes);
  for (const bool alone : {false, true}) {
    CAPTURE(alone);
    REQUIRE(read_c(clean, alone).size() == 58);
    REQUIRE_THROWS_WITH(read_c(marked, alone),
                        marked +
                            ": failed to read row group 0: IOError: Column is noted as encrypted but no file "
                            "decryptor");
  }
}

TEST_CASE("a data page v2 that parquet-cpp before Arrow 3.0.0 compressed and marked uncompressed is decompressed") {
  // Arrow reads such a page as the compressed page it is.
  TempDir dir;
  // Arrow writes as uncompressed a data page v2 that the codec does not
  // shrink, which such a writer did not, so 'c' is the file's only column.
  const std::string clean = (dir.path / "clean.parquet").string();
  const std::shared_ptr<arrow::Array> words = random_words(400, 11, true);
  write_as(clean, *arrow::Table::Make(arrow::schema({arrow::field("c", words->type())}), {words}),
           "parquet-cpp version 1.5.1", parquet::Compression::SNAPPY, true);
  const std::string damaged = (dir.path / "damaged.parquet").string();
  std::string bytes = file_contents(clean);
  // A data page v2 header holds fields 1 to 3 (see page_header_field), then
  // its data page v2 header (field 8, a struct: 0x5c), which opens with
  // fields 1 to 6, each an i32, and then is_compressed (field 7, a bool that
  // is true: 0x11, or false: 0x12).
  const ChunkPlace place = chunk_place(clean, 0, 0);
  REQUIRE(place.first_data == place.last_data);
  std::size_t at = page_header_field(bytes, place.last_data, 3).at;
  while ((static_cast<uint8_t>(bytes.at(at)) & 0x80u) != 0) ++at;
  REQUIRE(bytes.at(++at) == '\x5c');
  for (int field = 1; field <= 6; ++field) {
    REQUIRE(bytes.at(++at) == '\x15');
    while ((static_cast<uint8_t>(bytes.at(++at)) & 0x80u) != 0) {
    }
  }
  REQUIRE(bytes.at(++at) == '\x11');
  bytes[at] = '\x12';
  write_contents(damaged, bytes);
  for (const bool alone : {false, true}) {
    CAPTURE(alone);
    const std::vector<std::shared_ptr<arrow::Array>> written = read_c(clean, alone);
    REQUIRE(written.size() == 58);
    REQUIRE(same_arrays(read_c(damaged, alone), written));
  }
}

namespace {

using Words = std::vector<std::optional<std::string>>;

// One column as batch_from_arrow hands it to the engine.
std::shared_ptr<arrow::Array> from_batch(const std::shared_ptr<arrow::Array>& column) {
  const auto batch =
      arrow::RecordBatch::Make(arrow::schema({arrow::field("c", column->type())}), column->length(), {column});
  return fft::batch_from_arrow(*batch).cols[0];
}

// The strings or bytes of an array, a null as nullopt.
Words binary_values(const arrow::Array& array) {
  Words out;
  for (int64_t i = 0; i < array.length(); ++i) {
    if (array.IsNull(i)) {
      out.emplace_back();
    } else if (arrow::is_large_binary_like(array.type_id())) {
      out.emplace_back(static_cast<const arrow::LargeBinaryArray&>(array).GetString(i));
    } else {
      out.emplace_back(static_cast<const arrow::BinaryArray&>(array).GetString(i));
    }
  }
  return out;
}

Words entries_of(const arrow::Array& column) {
  return binary_values(*static_cast<const arrow::DictionaryArray&>(column).dictionary());
}

// The type of a dictionary column's entries, as the array of entries names it.
std::string entries_type(const arrow::Array& column) {
  return static_cast<const arrow::DictionaryArray&>(column).dictionary()->type()->ToString();
}

// What each row of a dictionary column of strings or bytes holds: nullopt for
// a null row, and for a row whose entry is null.
Words row_values(const arrow::Array& column) {
  const auto& dictionary = static_cast<const arrow::DictionaryArray&>(column);
  const Words entries = entries_of(column);
  Words out;
  for (int64_t row = 0; row < column.length(); ++row) {
    out.push_back(column.IsNull(row) ? std::nullopt
                                     : entries.at(static_cast<std::size_t>(dictionary.GetValueIndex(row))));
  }
  return out;
}

// The int32 index stored in every slot of a dictionary column, null slots
// included.
std::vector<int32_t> stored_indices(const arrow::Array& column) {
  const arrow::ArrayData& data = *static_cast<const arrow::DictionaryArray&>(column).indices()->data();
  REQUIRE(data.type->id() == arrow::Type::INT32);
  const int32_t* values = data.GetValues<int32_t>(1);
  return {values, values + data.length};
}

// A dictionary column of `entries`, with a row per index and a null row per
// nullopt, checked by Arrow.
template <typename IndexType = arrow::Int32Type>
std::shared_ptr<arrow::Array> dictionary_column(const std::shared_ptr<arrow::Array>& entries,
                                                const std::vector<std::optional<typename IndexType::c_type>>& rows) {
  auto column = arrow::DictionaryArray::FromArrays(numeric_column<IndexType>(rows), entries);
  REQUIRE(column.ok());
  REQUIRE((*column)->ValidateFull().ok());
  return *column;
}

// One row group of one string column "c", written by Arrow with eight values
// to a write batch. `limit` is the dictionary page limit in bytes, which the
// writer checks after each write batch; 0 writes no dictionary at all.
std::string string_file(const TempDir& dir, const std::string& name, const Words& rows, int64_t limit) {
  const auto table = arrow::Table::Make(arrow::schema({arrow::field("c", arrow::utf8())}), {utf8_column(rows)});
  const std::string path = (dir.path / (name + ".parquet")).string();
  auto output = arrow::io::FileOutputStream::Open(path);
  REQUIRE(output.ok());
  parquet::WriterProperties::Builder properties;
  properties.write_batch_size(8);
  if (limit == 0) {
    properties.disable_dictionary();
  } else {
    properties.dictionary_pagesize_limit(limit);
  }
  REQUIRE(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *output, 1024, properties.build()).ok());
  REQUIRE((*output)->Close().ok());
  return path;
}

}  // namespace

TEST_CASE("a dictionary with more entries than rows that hold a value keeps the entries in use, in order of use") {
  const auto letters = utf8_column({"a", "b", "c", "d", "e", "f"});

  // Rows use the entries 4, 1 and 5 of six: the entries come out in the order
  // the rows first use them, and a repeated one once.
  const auto column = dictionary_column(letters, {4, 1, 4, 5});
  const auto trimmed = from_batch(column);
  REQUIRE(trimmed->type()->Equals(*column->type()));
  REQUIRE(entries_type(*trimmed) == "string");
  REQUIRE(trimmed->ValidateFull().ok());
  REQUIRE(entries_of(*trimmed) == Words{"e", "b", "f"});
  REQUIRE(stored_indices(*trimmed) == std::vector<int32_t>{0, 1, 0, 2});
  REQUIRE(row_values(*trimmed) == Words{"e", "b", "e", "f"});

  // One entry more than rows is enough, and the entries need not be next to
  // each other in the dictionary.
  const auto barely = from_batch(dictionary_column(letters, {5, 0, 5, 3, 0}));
  REQUIRE(entries_of(*barely) == Words{"f", "a", "d"});
  REQUIRE(row_values(*barely) == Words{"f", "a", "f", "d", "a"});

  // A null row's index is not a value. Here each null slot holds the largest
  // int32, far outside the dictionary: it is not followed, the row stays
  // null, and its slot is written as 0.
  const auto garbage = *arrow::DictionaryArray::FromArrays(
      arrow::dictionary(arrow::int32(), arrow::utf8()),
      fft::testing::indices_with_garbage<arrow::Int32Type>({2, std::nullopt, 0, std::nullopt, 2}), letters);
  const auto with_nulls = from_batch(garbage);
  REQUIRE(with_nulls->ValidateFull().ok());
  REQUIRE(with_nulls->null_count() == 2);
  REQUIRE(entries_of(*with_nulls) == Words{"c", "a"});
  REQUIRE(stored_indices(*with_nulls) == std::vector<int32_t>{0, 0, 1, 0, 0});
  REQUIRE(row_values(*with_nulls) == Words{"c", std::nullopt, "a", std::nullopt, "c"});

  // Null rows hold no value, so they do not count: of seven rows five hold
  // one, fewer than the six entries.
  const auto sparse = from_batch(dictionary_column(letters, {5, std::nullopt, 4, 3, std::nullopt, 2, 1}));
  REQUIRE(sparse->ValidateFull().ok());
  REQUIRE(entries_of(*sparse) == Words{"f", "e", "d", "c", "b"});
  REQUIRE(row_values(*sparse) == Words{"f", std::nullopt, "e", "d", std::nullopt, "c", "b"});

  // A batch of nulls uses no entry and keeps none, however many rows it has.
  for (const std::size_t rows : {std::size_t{3}, std::size_t{6}, std::size_t{9}}) {
    CAPTURE(rows);
    const auto all_null = from_batch(dictionary_column(letters, std::vector<std::optional<int32_t>>(rows)));
    REQUIRE(all_null->ValidateFull().ok());
    REQUIRE(all_null->type()->Equals(*column->type()));
    REQUIRE(all_null->null_count() == static_cast<int64_t>(rows));
    REQUIRE(entries_of(*all_null).empty());
    REQUIRE(stored_indices(*all_null) == std::vector<int32_t>(rows, 0));
    REQUIRE(row_values(*all_null) == Words(rows));
  }

  // A batch without rows keeps none either.
  const auto no_rows = from_batch(dictionary_column(letters, {}));
  REQUIRE(no_rows->ValidateFull().ok());
  REQUIRE(no_rows->type()->Equals(*column->type()));
  REQUIRE(no_rows->length() == 0);
  REQUIRE(entries_of(*no_rows).empty());
}

TEST_CASE("every dictionary column of a batch keeps the entries its own rows use") {
  const auto letters = utf8_column({"a", "b", "c", "d", "e", "f"});

  // The first and the third column are dictionaries over the same six
  // entries and use different ones; the second holds numbers and passes as
  // the array it is.
  const auto first = dictionary_column(letters, {4, 1, 4, 5});
  const auto numbers = numeric_column<arrow::Int64Type>({7, 8, 9, 10});
  const auto third = dictionary_column(letters, {3, 3, 0, 2});
  const auto batch = arrow::RecordBatch::Make(
      arrow::schema({arrow::field("first", first->type()), arrow::field("numbers", numbers->type()),
                     arrow::field("third", third->type())}),
      4, {first, numbers, third});
  const fft::Batch cut = fft::batch_from_arrow(*batch);
  REQUIRE(cut.rows == 4);
  REQUIRE(cut.names == std::vector<std::string>{"first", "numbers", "third"});
  REQUIRE(entries_of(*cut.cols[0]) == Words{"e", "b", "f"});
  REQUIRE(row_values(*cut.cols[0]) == Words{"e", "b", "e", "f"});
  REQUIRE(cut.cols[1] == numbers);
  REQUIRE(entries_of(*cut.cols[2]) == Words{"d", "a", "c"});
  REQUIRE(row_values(*cut.cols[2]) == Words{"d", "d", "a", "c"});
}

TEST_CASE("a trimmed dictionary column keeps its values through slices, wide offsets, bytes and null entries") {
  const auto letters = utf8_column({"a", "b", "c", "d", "e", "f"});

  // A slice of rows: its first row is the third of the buffers. The two rows
  // before it use an entry ("f") that the slice does not, and the null among
  // them is not the slice's null.
  const auto sliced = dictionary_column(letters, {5, std::nullopt, 0, 2, std::nullopt, 1, 3})->Slice(2, 4);
  REQUIRE(sliced->offset() == 2);
  const auto from_slice = from_batch(sliced);
  REQUIRE(from_slice->ValidateFull().ok());
  REQUIRE(from_slice->offset() == 0);
  REQUIRE(from_slice->null_count() == 1);
  REQUIRE(entries_of(*from_slice) == Words{"a", "c", "b"});
  REQUIRE(stored_indices(*from_slice) == std::vector<int32_t>{0, 1, 0, 2});
  REQUIRE(row_values(*from_slice) == Words{"a", "c", std::nullopt, "b"});

  // A slice of entries: the dictionary starts at the third entry of its
  // buffers, so index 0 is "c".
  const auto late = dictionary_column(letters->Slice(2), {3, 0, 3});
  REQUIRE(entries_of(*from_batch(late)) == Words{"f", "c"});
  REQUIRE(row_values(*from_batch(late)) == Words{"f", "c", "f"});

  // Strings with 64-bit offsets, and bytes with either width, keep their type.
  const auto wide = dictionary_column(fft::testing::large_utf8_column({"a", "b", "c", "d"}), {3, 1});
  REQUIRE(from_batch(wide)->type()->Equals(*arrow::dictionary(arrow::int32(), arrow::large_utf8())));
  REQUIRE(entries_type(*from_batch(wide)) == "large_string");
  REQUIRE(entries_of(*from_batch(wide)) == Words{"d", "b"});
  REQUIRE(row_values(*from_batch(wide)) == Words{"d", "b"});
  for (const bool large : {false, true}) {
    CAPTURE(large);
    const Words stored{"a", std::string("\0\xff", 2), "c"};
    const auto type = large ? arrow::large_binary() : arrow::binary();
    const auto text = large ? fft::testing::large_utf8_column(stored) : utf8_column(stored);
    const auto bytes = dictionary_column(*text->View(type), {1, 1});
    const auto trimmed_bytes = from_batch(bytes);
    REQUIRE(trimmed_bytes->type()->Equals(*arrow::dictionary(arrow::int32(), type)));
    REQUIRE(entries_type(*trimmed_bytes) == type->ToString());
    REQUIRE(entries_of(*trimmed_bytes) == Words{std::string("\0\xff", 2)});
    REQUIRE(row_values(*trimmed_bytes) == Words{std::string("\0\xff", 2), std::string("\0\xff", 2)});
    // That one entry is a slice of the dictionary. The entries 2 and 1,
    // first used in that order, are copied, and the copy is of bytes too.
    const auto copied_bytes = from_batch(dictionary_column(*text->View(type), {2, 1}));
    REQUIRE(copied_bytes->ValidateFull().ok());
    REQUIRE(copied_bytes->type()->Equals(*arrow::dictionary(arrow::int32(), type)));
    REQUIRE(entries_type(*copied_bytes) == type->ToString());
    REQUIRE(entries_of(*copied_bytes) == Words{"c", std::string("\0\xff", 2)});
    REQUIRE(row_values(*copied_bytes) == Words{"c", std::string("\0\xff", 2)});
  }

  // A null entry, which only an array made in memory holds, stays a null
  // entry for the rows that use it; one that no row uses is dropped. The
  // entries 2 and 1, first used in that order, are copied; the entries 1 and
  // 2 are a slice of the dictionary.
  const auto holes = utf8_column({"a", std::nullopt, "c", std::nullopt, "e"});
  const auto copied = from_batch(dictionary_column(holes, {2, 1, 2}));
  REQUIRE(copied->ValidateFull().ok());
  REQUIRE(copied->null_count() == 0);  // the rows hold indices; their entry is the null
  REQUIRE(entries_of(*copied) == Words{"c", std::nullopt});
  REQUIRE(row_values(*copied) == Words{"c", std::nullopt, "c"});
  const auto in_slice = from_batch(dictionary_column(holes, {1, 2, 1}));
  REQUIRE(in_slice->ValidateFull().ok());
  REQUIRE(in_slice->null_count() == 0);
  REQUIRE(entries_of(*in_slice) == Words{std::nullopt, "c"});
  REQUIRE(row_values(*in_slice) == Words{std::nullopt, "c", std::nullopt});

  // An empty string is a value like any other.
  const auto blanks = from_batch(dictionary_column(utf8_column({"a", "", "c", "", "e"}), {3, 0, 3}));
  REQUIRE(entries_of(*blanks) == Words{"", "a"});
  REQUIRE(row_values(*blanks) == Words{"", "a", ""});

  // Two entries with equal text are two entries: rows are told apart by
  // index, as the writer of the file numbered them.
  const auto twins = from_batch(dictionary_column(utf8_column({"a", "a", "b", "c"}), {1, 0, 1}));
  REQUIRE(entries_of(*twins) == Words{"a", "a"});
  REQUIRE(stored_indices(*twins) == std::vector<int32_t>{0, 1, 0});
}

TEST_CASE("entries used as one run, in the dictionary's order, are kept as a slice of it and not copied") {
  const auto letters = utf8_column({"a", "b", "c", "d", "e", "f"});
  const auto shared = letters->data()->buffers[2];  // the bytes of the six entries
  const auto bytes_of = [](const arrow::Array& column) {
    return static_cast<const arrow::DictionaryArray&>(column).dictionary()->data()->buffers[2];
  };

  // The rows first use the entries 2, 3 and 4, in that order, with a repeat
  // and a null between them.
  const auto run = from_batch(dictionary_column(letters, {2, 3, 3, std::nullopt, 2, 4}));
  REQUIRE(run->ValidateFull().ok());
  REQUIRE(entries_of(*run) == Words{"c", "d", "e"});
  REQUIRE(stored_indices(*run) == std::vector<int32_t>{0, 1, 1, 0, 0, 2});
  REQUIRE(row_values(*run) == Words{"c", "d", "d", std::nullopt, "c", "e"});
  REQUIRE(bytes_of(*run) == shared);

  // The same entries first used in another order, and entries with a gap
  // between them, are copied in the order of their first use.
  const auto mixed = from_batch(dictionary_column(letters, {2, 4, 3}));
  REQUIRE(entries_of(*mixed) == Words{"c", "e", "d"});
  REQUIRE(row_values(*mixed) == Words{"c", "e", "d"});
  REQUIRE(bytes_of(*mixed) != shared);
  const auto gap = from_batch(dictionary_column(letters, {2, 3, 5}));
  REQUIRE(entries_of(*gap) == Words{"c", "d", "f"});
  REQUIRE(row_values(*gap) == Words{"c", "d", "f"});
  REQUIRE(bytes_of(*gap) != shared);

  // A run of a dictionary that is itself a slice is counted from that
  // slice's first entry.
  const auto late = from_batch(dictionary_column(letters->Slice(2), {1, 2}));
  REQUIRE(late->ValidateFull().ok());
  REQUIRE(entries_of(*late) == Words{"d", "e"});
  REQUIRE(row_values(*late) == Words{"d", "e"});
  REQUIRE(bytes_of(*late) == shared);
}

TEST_CASE("a dictionary with no more entries than values, or one the reader never gives, is left as it is") {
  const auto letters = utf8_column({"a", "b", "c", "d", "e", "f"});
  const auto unchanged = [](const std::shared_ptr<arrow::Array>& column) { return from_batch(column) == column; };

  // As many entries as rows that hold a value, used or not, or fewer: the
  // kernels' caches and the sink are sized for that.
  REQUIRE(unchanged(dictionary_column(letters, {0, 1, 2, 3, 4, 5})));
  REQUIRE(unchanged(dictionary_column(letters, {5, 5, 5, 5, 5, 5})));
  REQUIRE(unchanged(dictionary_column(letters, {0, std::nullopt, 0, 0, 0, 0, 0})));
  REQUIRE(unchanged(dictionary_column(letters->Slice(0, 0), {std::nullopt, std::nullopt})));
  REQUIRE_FALSE(unchanged(dictionary_column(letters, {0, 1, 2, 3, 4})));
  REQUIRE_FALSE(unchanged(dictionary_column(letters, {0, std::nullopt, 0, 0, 0, 0})));

  // Indices of any type but int32, which only an array made in memory has.
  REQUIRE(unchanged(dictionary_column<arrow::Int8Type>(letters, {4, 1})));
  REQUIRE(unchanged(dictionary_column<arrow::Int16Type>(letters, {4, 1})));
  REQUIRE(unchanged(dictionary_column<arrow::Int64Type>(letters, {4, 1})));
  REQUIRE(unchanged(dictionary_column<arrow::UInt8Type>(letters, {4, 1})));
  REQUIRE(unchanged(dictionary_column<arrow::UInt16Type>(letters, {4, 1})));
  REQUIRE(unchanged(dictionary_column<arrow::UInt32Type>(letters, {4, 1})));
  REQUIRE(unchanged(dictionary_column<arrow::UInt64Type>(letters, {4, 1})));

  // Entries that are neither strings nor bytes.
  REQUIRE(unchanged(dictionary_column(numeric_column<arrow::Int64Type>({10, 11, 12, 13}), {3, 1})));

  // A type that says the order of its entries has a meaning: numbering the
  // entries by first use would change that order.
  const auto ordered = *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::utf8(), true),
                                                           numeric_column<arrow::Int32Type>({4, 1}), letters);
  REQUIRE(unchanged(ordered));

  // A row whose index lies outside the dictionary, past its end or before
  // its start: no entry is read for it. Arrow's own check would refuse these
  // columns, so they are made without it. The first is one past the end of
  // three empty strings, where reading the entry would find the zeros that
  // pad Arrow's buffers and not fail by itself.
  const auto one_past =
      std::make_shared<arrow::DictionaryArray>(arrow::dictionary(arrow::int32(), arrow::utf8()),
                                               numeric_column<arrow::Int32Type>({0, 3}), utf8_column({"", "", ""}));
  REQUIRE(unchanged(one_past));
  for (const int32_t outside : {6, std::numeric_limits<int32_t>::max(), -1, std::numeric_limits<int32_t>::min()}) {
    CAPTURE(outside);
    const auto broken = std::make_shared<arrow::DictionaryArray>(
        arrow::dictionary(arrow::int32(), arrow::utf8()), numeric_column<arrow::Int32Type>({2, outside}), letters);
    REQUIRE(unchanged(broken));
  }
}

TEST_CASE("random dictionary columns keep every row's value, and exactly the entries in use") {
  // 400 columns from a fixed generator: up to 39 rows over up to 59 entries,
  // nulls in none, some or all rows, rows and entries sliced or not. One
  // column in four walks forward through its entries, a row repeating the
  // entry before it or taking the next one, so the entries in use are a run.
  uint64_t state = 20;
  const auto draw = [&](uint64_t below) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (state >> 33) % below;
  };
  int trimmed_columns = 0;
  int sliced = 0;  // of those, the ones whose entries are a slice of the column's dictionary
  for (int round = 0; round < 400; ++round) {
    CAPTURE(round);
    const auto entry_offset = static_cast<int64_t>(draw(3));
    const auto entry_count = static_cast<int64_t>(draw(60));
    const auto row_offset = static_cast<int64_t>(draw(3));
    const auto row_count = static_cast<int64_t>(draw(40));
    const uint64_t null_share = draw(3);  // 0: none, 1: one row in four, 2: every row
    const bool walk = draw(4) == 0;
    auto next = static_cast<int32_t>(entry_count == 0 ? 0 : draw(static_cast<uint64_t>(entry_count)));
    Words words;
    for (int64_t entry = 0; entry < entry_offset + entry_count; ++entry) {
      words.emplace_back("w" + std::to_string(entry) + std::string(static_cast<std::size_t>(draw(4)), 'x'));
    }
    std::vector<std::optional<int32_t>> indices;
    for (int64_t row = 0; row < row_offset + row_count; ++row) {
      const bool null = entry_count == 0 || null_share == 2 || (null_share == 1 && draw(4) == 0);
      if (null) {
        indices.emplace_back();
      } else if (walk) {
        indices.emplace_back(next);
        if (next + 1 < entry_count && draw(2) == 0) ++next;
      } else {
        indices.emplace_back(static_cast<int32_t>(draw(static_cast<uint64_t>(entry_count))));
      }
    }
    const auto column = dictionary_column(utf8_column(words)->Slice(entry_offset), indices)->Slice(row_offset);
    const auto result = from_batch(column);
    REQUIRE(result->ValidateFull().ok());
    REQUIRE(result->length() == row_count);
    REQUIRE(result->null_count() == column->null_count());
    REQUIRE(entries_type(*result) == "string");
    REQUIRE(row_values(*result) == row_values(*column));
    if (entry_count <= row_count - column->null_count()) {
      REQUIRE(result == column);
      continue;
    }
    ++trimmed_columns;
    // The entries are the distinct indices of the valid rows, in row order.
    std::vector<int32_t> used;
    Words expected;
    for (int64_t row = 0; row < row_count; ++row) {
      const auto& index = indices[static_cast<std::size_t>(row_offset + row)];
      if (!index || std::find(used.begin(), used.end(), *index) != used.end()) continue;
      used.push_back(*index);
      expected.push_back(words[static_cast<std::size_t>(entry_offset + *index)]);
    }
    REQUIRE(entries_of(*result) == expected);
    const auto& kept = *static_cast<const arrow::DictionaryArray&>(*result).dictionary();
    const auto& given = *static_cast<const arrow::DictionaryArray&>(*column).dictionary();
    if (kept.data()->buffers[2] == given.data()->buffers[2]) ++sliced;
  }
  INFO("trimmed " << trimmed_columns << " columns, " << sliced << " of them to a slice");
  REQUIRE(trimmed_columns > 100);
  REQUIRE(sliced > 40);
  REQUIRE(trimmed_columns - sliced > 100);
}

// REGRESSION: a batch carries only the dictionary entries its rows use. The
// reader builds one dictionary for a column chunk of plain pages as it reads
// it, and every batch used to arrive with all the entries of the batches
// before it, which a sink then wrote again.
TEST_CASE("each batch of a row group stored with plain pages carries the entries of its own rows") {
  TempDir dir;
  // 40 rows read 8 at a time. Most hold a value of their own; rows 17 and 33
  // repeat row 3, so their batches use an entry that an earlier batch added,
  // and rows 5 and 22 are null.
  Words rows;
  for (int row = 0; row < 40; ++row) rows.emplace_back("value-" + std::to_string(100 + row));
  rows[17] = rows[33] = rows[3];
  rows[5] = rows[22] = std::nullopt;

  // Written without a dictionary, every page is plain. With a dictionary page
  // limit of 64 bytes the writer gives its dictionary up after the first
  // write batch of 8 values and stores the rest plain.
  const std::string plain = string_file(dir, "plain", rows, 0);
  const ChunkPages plain_pages = chunk_pages(plain, 0);
  REQUIRE(plain_pages.dictionary_entries == 0);
  REQUIRE(plain_pages.index_values == 0);
  REQUIRE(plain_pages.plain_values == 40);
  const std::string fallen_back = string_file(dir, "fallen_back", rows, 64);
  const ChunkPages fallen_back_pages = chunk_pages(fallen_back, 0);
  REQUIRE(fallen_back_pages.dictionary_entries > 0);
  REQUIRE(fallen_back_pages.index_values > 0);
  REQUIRE(fallen_back_pages.plain_values > 0);

  for (const std::string& path : {plain, fallen_back}) {
    CAPTURE(path);
    auto source = fft::open_source({path});
    // Read as one batch, the row group has one dictionary of its 36 distinct
    // values.
    const fft::Batch whole = read_task(*source, 0);
    REQUIRE(entries_of(*whole.cols[0]).size() == 36);
    REQUIRE(row_values(*whole.cols[0]) == rows);

    Words streamed;
    std::size_t batches = 0;
    source->readers(1, nullptr)[0]->read_batches(source->plan_tasks()[0], 8, [&](fft::Batch batch) {
      CAPTURE(batches);
      REQUIRE(batch.rows == 8);
      const Words values = row_values(*batch.cols[0]);
      Words distinct;
      for (const auto& value : values) {
        if (value && std::find(distinct.begin(), distinct.end(), value) == distinct.end()) distinct.push_back(value);
      }
      REQUIRE(entries_of(*batch.cols[0]) == distinct);
      streamed.insert(streamed.end(), values.begin(), values.end());
      ++batches;
    });
    REQUIRE(batches == 5);
    REQUIRE(streamed == rows);
  }
}

TEST_CASE("write_part refuses rows without columns") {
  TempDir dir;
  fft::Batch batch;
  batch.rows = 3;
  REQUIRE_THROWS_WITH(fft::write_part(dir.path.string(), 0, batch), ContainsSubstring("no columns"));
}

TEST_CASE("part names sort in task order across decimal widths") {
  TempDir dir;
  const fft::Batch row = make_batch({"x"}, {f64_column({1})});
  const auto write = [&](std::size_t index, std::size_t last) {
    fft::PartWriter writer(dir.path.string(), index, 1, last);
    writer.append(row);
    return std::filesystem::path(writer.finish()).filename().string();
  };
  REQUIRE(write(0, 99999) == "part-00000.parquet");
  REQUIRE(write(0, 100000) == "part-000000.parquet");
  REQUIRE(write(99999, 100000) == "part-099999.parquet");
  REQUIRE(write(100000, 100000) == "part-100000.parquet");
}

TEST_CASE("PartWriter writes its batches as one ordered part and keeps one only until its row group is written") {
  TempDir dir;
  fft::PartWriter writer(dir.path.string(), 7, 5);
  const auto output = (dir.path / "part-00007.parquet").string();
  std::weak_ptr<arrow::Array> released;
  {
    auto values = f64_column({90.0, 1.0, 2.0, 91.0})->Slice(1, 2);
    released = values;
    writer.append(make_batch({"s", "x"}, {utf8_column({"a", "b"}), values}));
  }
  REQUIRE_FALSE(released.expired());  // the batch waits for the rest of its row group
  REQUIRE_FALSE(std::filesystem::exists(output));
  REQUIRE(std::filesystem::exists(output + ".tmp"));
  writer.append(make_batch({"s", "x"}, {utf8_column({}), f64_column({})}));
  writer.append(make_batch({"s", "x"}, {utf8_column({"c", std::nullopt, "e"}), f64_column({3.0, 4.0, 5.0})}));
  REQUIRE(writer.finish() == output);
  REQUIRE(released.expired());
  REQUIRE(writer.finish() == output);
  REQUIRE_FALSE(std::filesystem::exists(output + ".tmp"));
  auto source = fft::open_source({output});
  REQUIRE(source->schema().cols == fft::Schema{{{"s", "utf8"}, {"x", "f64"}}}.cols);
  REQUIRE(source->task_rows() == std::vector<int64_t>{5});
  std::vector<double> actual;
  for (std::size_t task = 0; task < source->plan_tasks().size(); ++task) {
    auto batch = read_task(*source, task);
    const auto& values = static_cast<const arrow::DoubleArray&>(*batch.cols[1]);
    for (int64_t row = 0; row < batch.rows; ++row) actual.push_back(values.Value(row));
  }
  REQUIRE(actual == std::vector<double>{1.0, 2.0, 3.0, 4.0, 5.0});
  auto raw = parquet::ParquetFileReader::OpenFile(output);
  for (int group = 0; group < raw->metadata()->num_row_groups(); ++group) {
    for (int column = 0; column < raw->metadata()->num_columns(); ++column) {
      REQUIRE(raw->metadata()->RowGroup(group)->ColumnChunk(column)->compression() == parquet::Compression::SNAPPY);
    }
  }
  REQUIRE_THROWS_WITH(writer.append(make_batch({"s", "x"}, {utf8_column({}), f64_column({})})),
                      ContainsSubstring("no longer active"));
}

TEST_CASE("PartWriter creates one typed empty row group from empty batches") {
  TempDir dir;
  fft::PartWriter writer(dir.path.string(), 0, 0);
  const auto batch = make_batch({"s", "x"}, {utf8_column({}), f64_column({})});
  writer.append(batch);
  writer.append(batch);
  const auto output = writer.finish();
  auto source = fft::open_source({output});
  REQUIRE(source->task_rows() == std::vector<int64_t>{0});
  auto empty = read_task(*source, 0);
  REQUIRE(empty.names == batch.names);
  REQUIRE(empty.rows == 0);
  REQUIRE(source->schema().cols == fft::Schema{{{"s", "utf8"}, {"x", "f64"}}}.cols);
}

TEST_CASE("PartWriter accepts changing dictionary contents while preserving the column schema") {
  TempDir dir;
  fft::PartWriter writer(dir.path.string(), 0, 4);
  for (const std::vector<std::optional<std::string>>& entries :
       {std::vector<std::optional<std::string>>{"b", "a"}, {"c", "a"}}) {
    auto indices = numeric_column<arrow::Int32Type>({0, 1});
    auto dictionary = *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::utf8()), indices,
                                                          utf8_column(entries));
    writer.append(make_batch({"s"}, {dictionary}));
  }
  auto source = fft::open_source({writer.finish()});
  REQUIRE(source->schema().cols == fft::Schema{{{"s", "utf8"}}}.cols);
  std::vector<std::string> actual;
  for (std::size_t task = 0; task < source->plan_tasks().size(); ++task) {
    auto batch = read_task(*source, task);
    const auto& column = static_cast<const arrow::DictionaryArray&>(*batch.cols[0]);
    const auto& entries = static_cast<const arrow::StringArray&>(*column.dictionary());
    for (int64_t row = 0; row < column.length(); ++row) actual.push_back(entries.GetString(column.GetValueIndex(row)));
  }
  REQUIRE(actual == std::vector<std::string>{"b", "a", "c", "a"});
}

TEST_CASE("PartWriter rejects schema or row mismatches and removes incomplete output") {
  TempDir dir;
  const auto previous = fft::write_part(dir.path.string(), 0, make_batch({"x"}, {f64_column({7.0})}));
  const auto previous_size = std::filesystem::file_size(previous);
  for (int failure = 0; failure < 6; ++failure) {
    fft::PartWriter writer(dir.path.string(), 0, 3);
    writer.append(make_batch({"x"}, {f64_column({1.0})}));
    switch (failure) {
      case 0:
        REQUIRE_THROWS_WITH(writer.finish(), ContainsSubstring("produced 1 rows, expected 3"));
        break;
      case 1:
        REQUIRE_THROWS_WITH(writer.append(make_batch({"x"}, {f64_column({2.0, 3.0, 4.0})})),
                            ContainsSubstring("exceeds expected total"));
        break;
      case 2:
        REQUIRE_THROWS_WITH(writer.append(make_batch({"x"}, {numeric_column<arrow::Int64Type>({2})})),
                            ContainsSubstring("schema differs"));
        break;
      case 3:
        REQUIRE_THROWS_WITH(writer.append(make_batch({"renamed"}, {f64_column({2.0})})),
                            ContainsSubstring("schema differs"));
        break;
      case 4: {
        auto malformed = make_batch({"x"}, {f64_column({2.0})});
        malformed.rows = 2;
        REQUIRE_THROWS_WITH(writer.append(malformed), ContainsSubstring("length differs"));
        break;
      }
      case 5: {
        auto malformed = make_batch({"x"}, {f64_column({2.0})});
        malformed.cols.clear();
        REQUIRE_THROWS_WITH(writer.append(malformed), ContainsSubstring("names and arrays differ"));
        break;
      }
    }
    REQUIRE_FALSE(std::filesystem::exists(previous + ".tmp"));
    REQUIRE(std::filesystem::file_size(previous) == previous_size);
    auto source = fft::open_source({previous});
    auto original = read_task(*source, 0);
    REQUIRE(static_cast<const arrow::DoubleArray&>(*original.cols[0]).Value(0) == 7.0);
    REQUIRE_THROWS_WITH(writer.finish(), ContainsSubstring("no longer active"));
  }
  {
    fft::PartWriter writer(dir.path.string(), 1, 2);
    writer.append(make_batch({"x"}, {f64_column({1.0})}));
  }
  REQUIRE_FALSE(std::filesystem::exists(part(dir, 1)));
  REQUIRE_FALSE(std::filesystem::exists(part(dir, 1) + ".tmp"));
}

TEST_CASE("PartWriter removes temporary output when publication or initialization fails") {
  TempDir dir;
  std::filesystem::create_directory(part(dir, 0));
  fft::PartWriter writer(dir.path.string(), 0, 1);
  writer.append(make_batch({"x"}, {f64_column({1.0})}));
  REQUIRE_THROWS_AS(writer.finish(), fft::Error);
  REQUIRE(std::filesystem::is_directory(part(dir, 0)));
  REQUIRE_FALSE(std::filesystem::exists(part(dir, 0) + ".tmp"));
  fft::PartWriter missing((dir.path / "missing").string(), 0, 1);
  REQUIRE_THROWS_WITH(missing.append(make_batch({"x"}, {f64_column({1.0})})), ContainsSubstring("missing"));
  fft::PartWriter no_schema(dir.path.string(), 1, 0);
  REQUIRE_THROWS_WITH(no_schema.finish(), ContainsSubstring("no batches supplied"));
  REQUIRE_FALSE(std::filesystem::exists(part(dir, 1) + ".tmp"));
}

TEST_CASE("PartWriter closes a row group once it holds 4,096 rows or six batches") {
  // Each layout is the rows of the batches appended and the row groups the
  // part must hold. The values count up, so a batch out of order or written
  // twice shows.
  struct Layout {
    std::vector<int64_t> batches, row_groups;
  };
  const std::vector<Layout> layouts{
      {{3, 3, 3, 3, 3}, {15}},           // fewer than six: one row group at finish
      {{3, 3, 3, 3, 3, 3}, {18}},        // six
      {{3, 3, 3, 3, 3, 3, 3}, {18, 3}},  // the seventh starts the next
      {{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}, {21, 57, 13}},
      {{3, 0, 3, 0, 3, 3, 3, 3, 3}, {18, 3}},  // a batch without rows is no batch of a row group
      {{4096, 4096, 5}, {4096, 4096, 5}},      // a batch of 4,096 rows is a row group of its own
      {{3, 4096}, {4099}},                     // unless batches wait: it joins them and closes theirs
      {{4095, 1, 7}, {4096, 7}},               // the batch that brings the 4,096th row closes it
      {{4095, 4095, 2}, {8190, 2}},
      {{2000, 2000, 2000, 2000}, {6000, 2000}},
      {{682, 682, 682, 682, 682, 682, 682}, {4092, 682}},  // six batches close it short of 4,096 rows
      {{65536, 65536}, {65536, 65536}},                    // a narrow output: a row group per batch
      {{40000, 40000, 20000}, {40000, 40000, 20000}},
      {{65536, 1, 1, 1, 1, 1, 1, 1}, {65536, 6, 1}},
      {{4000, 65536, 3}, {4000, 65536, 3}},  // 69,536 rows would pass 65,536, so the waiting batch goes first
      {{3, 70000, 3}, {3, 70000, 3}},        // a batch of more than 65,536 rows is a row group by itself
  };
  for (const Layout& layout : layouts) {
    CAPTURE(layout.batches);
    TempDir dir;
    int64_t total = 0;
    for (const int64_t rows : layout.batches) total += rows;
    fft::PartWriter writer(dir.path.string(), 0, total);
    double next = 0.0;
    for (const int64_t rows : layout.batches) {
      std::vector<double> values(static_cast<std::size_t>(rows));
      for (double& value : values) value = next++;
      writer.append(make_batch({"x"}, {f64_column(values)}));
    }
    auto source = fft::open_source({writer.finish()});
    REQUIRE(source->task_rows() == layout.row_groups);
    double expected = 0.0;
    for (std::size_t task = 0; task < source->plan_tasks().size(); ++task) {
      const fft::Batch batch = read_task(*source, task);
      const auto& values = static_cast<const arrow::DoubleArray&>(*batch.cols[0]);
      for (int64_t row = 0; row < values.length(); ++row) REQUIRE(values.Value(row) == expected++);
    }
    REQUIRE(expected == static_cast<double>(total));
  }
}

namespace {

// A column of `rows` fixed-size binary values of 1 MiB each, without a
// validity bitmap, so that its buffers hold exactly `rows` MiB.
std::shared_ptr<arrow::Array> mebibyte_values(int64_t rows) {
  constexpr int32_t width = 1 << 20;
  auto buffer = arrow::AllocateBuffer(rows * width);
  REQUIRE(buffer.ok());
  std::memset((*buffer)->mutable_data(), 0, static_cast<std::size_t>(rows * width));
  return std::make_shared<arrow::FixedSizeBinaryArray>(arrow::fixed_size_binary(width), rows,
                                                       std::shared_ptr<arrow::Buffer>(std::move(*buffer)));
}

}  // namespace

// REGRESSION: a row group closes once one more batch as large as its last
// would bring it past 36 MiB. Six batches used to wait whatever their bytes,
// so a wide output with long strings took more memory than a row group per
// batch.
TEST_CASE("PartWriter closes a row group once one more batch as large as its last would pass 36 MiB") {
  // Each value holds 1 MiB, so each layout lists the MiB of the batches
  // appended and of the row groups the part must hold.
  struct Layout {
    std::vector<int64_t> batches, row_groups;
  };
  const std::vector<Layout> layouts{
      {{19, 19}, {19, 19}},          // more than half of 36 MiB never waits
      {{18, 18}, {36}},              // half of it waits for one more
      {{11, 11, 11, 11}, {33, 11}},  // a fourth batch of 11 MiB would pass 36
      {{6, 6, 6, 6, 6, 6}, {36}},    // six of 6 MiB fit
      {{1, 1, 30, 1, 1}, {32, 2}},   // the last batch is the one that counts
      {{1, 18, 1}, {19, 1}},         // 19 MiB and another 18 would be 37
  };
  for (const Layout& layout : layouts) {
    CAPTURE(layout.batches);
    TempDir dir;
    int64_t total = 0;
    for (const int64_t rows : layout.batches) total += rows;
    fft::PartWriter writer(dir.path.string(), 0, total);
    for (const int64_t rows : layout.batches) writer.append(make_batch({"v"}, {mebibyte_values(rows)}));
    REQUIRE(fft::open_source({writer.finish()})->task_rows() == layout.row_groups);
  }
}

TEST_CASE("PartWriter holds no more than the batches of one row group") {
  // The sixth batch writes the row group, which releases all six. Until then
  // each is held, and the seventh waits in turn.
  TempDir dir;
  fft::PartWriter writer(dir.path.string(), 0, 14);
  std::vector<std::weak_ptr<arrow::Array>> appended;
  const auto held = [&] {
    return std::count_if(appended.begin(), appended.end(),
                         [](const std::weak_ptr<arrow::Array>& batch) { return !batch.expired(); });
  };
  for (int batch = 0; batch < 7; ++batch) {
    {
      auto values = f64_column({1.0, 2.0});
      appended.emplace_back(values);
      writer.append(make_batch({"x"}, {values}));
    }
    REQUIRE(held() == (batch < 5 ? batch + 1 : batch == 5 ? 0 : 1));
  }
  writer.abandon();
  REQUIRE(held() == 0);

  // A batch of 4,096 rows is a row group, so its own append writes it: an
  // output whose batches are that large holds none between appends.
  TempDir narrow;
  fft::PartWriter full(narrow.path.string(), 0, 2 * 4096);
  std::weak_ptr<arrow::Array> filled;
  {
    auto values = f64_column(std::vector<double>(4096, 1.0));
    filled = values;
    full.append(make_batch({"x"}, {values}));
  }
  REQUIRE(filled.expired());

  // A batch of more than 18 MiB, half of 36 MiB, is written by its own
  // append too, while one of 18 MiB waits for the next.
  TempDir large;
  fft::PartWriter bytes(large.path.string(), 0, 19 + 18);
  std::weak_ptr<arrow::Array> written, waiting;
  {
    auto values = mebibyte_values(19);
    written = values;
    bytes.append(make_batch({"v"}, {values}));
  }
  REQUIRE(written.expired());
  {
    auto values = mebibyte_values(18);
    waiting = values;
    bytes.append(make_batch({"v"}, {values}));
  }
  REQUIRE_FALSE(waiting.expired());
}

TEST_CASE("PartWriter counts the whole dictionary that a sliced dictionary keeps alive") {
  // A batch read as a dictionary from plain pages refers to a slice of the
  // dictionary the reader has built for its row group so far, and the slice
  // keeps all of it alive. Here each batch refers to 2 of the 19 entries of
  // 1 MiB of a dictionary of its own, so it counts 19 MiB, more than half of
  // 36 MiB, and is a row group of its own. Counted by the 2 MiB it refers
  // to, the two would share one.
  TempDir dir;
  fft::PartWriter writer(dir.path.string(), 0, 4);
  std::vector<std::optional<std::string>> expected;
  for (int batch = 0; batch < 2; ++batch) {
    std::vector<std::optional<std::string>> entries;
    for (int entry = 0; entry < 19; ++entry) {
      entries.emplace_back(std::string(std::size_t{1} << 20, static_cast<char>('a' + batch + entry)));
    }
    const auto column = *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::utf8()),
                                                            numeric_column<arrow::Int32Type>({1, 0}),
                                                            utf8_column(entries)->Slice(17, 2));
    writer.append(make_batch({"s"}, {column}));
    expected.push_back(entries[18]);
    expected.push_back(entries[17]);
  }
  const std::string output = writer.finish();
  REQUIRE(fft::open_source({output})->task_rows() == std::vector<int64_t>{2, 2});
  // Compared outside REQUIRE, which would print 4 MiB of strings on failure.
  const bool same = read_strings(output) == expected;
  REQUIRE(same);
}

TEST_CASE("PartWriter gives the batches of a row group one dictionary") {
  // A column read from plain pages comes with a dictionary that grows from
  // batch to batch. Arrow's writer keeps a row group's dictionary only while
  // every batch brings an equal one, and writes the later values plain, which
  // for 3,600 rows of five repeated words would be 3,000 words and not five.
  TempDir dir;
  const int64_t rows_each = 600;
  fft::PartWriter writer(dir.path.string(), 0, 6 * rows_each);
  std::vector<std::string> expected;
  for (int batch = 0; batch < 6; ++batch) {
    std::vector<std::optional<std::string>> entries;
    for (int word = 0; word <= batch % 5; ++word) entries.emplace_back("word-" + std::to_string(word));
    std::vector<std::optional<int32_t>> picks;
    for (int64_t row = 0; row < rows_each; ++row) {
      picks.emplace_back(static_cast<int32_t>(row % static_cast<int64_t>(entries.size())));
      expected.push_back(*entries[static_cast<std::size_t>(*picks.back())]);
    }
    auto column = *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::utf8()),
                                                      numeric_column<arrow::Int32Type>(picks), utf8_column(entries));
    writer.append(make_batch({"s"}, {column}));
  }
  const std::string output = writer.finish();
  auto raw = parquet::ParquetFileReader::OpenFile(output);
  REQUIRE(raw->metadata()->num_row_groups() == 1);
  // Five words and an index per row are 1,003 bytes before compression. With
  // the 3,000 rows after the first batch written plain they are 30,081.
  REQUIRE(raw->metadata()->RowGroup(0)->ColumnChunk(0)->total_uncompressed_size() < 4000);

  auto source = fft::open_source({output});
  const fft::Batch batch = read_task(*source, 0);
  const auto& column = static_cast<const arrow::DictionaryArray&>(*batch.cols[0]);
  const auto& words = static_cast<const arrow::StringArray&>(*column.dictionary());
  REQUIRE(column.length() == static_cast<int64_t>(expected.size()));
  for (int64_t row = 0; row < column.length(); ++row) {
    REQUIRE(words.GetString(column.GetValueIndex(row)) == expected[static_cast<std::size_t>(row)]);
  }
}

TEST_CASE("PartWriter's statistics of a dictionary column name only values the rows of its row group hold") {
  // Arrow's Parquet writer takes a dictionary column's minimum and maximum
  // from the entries a batch uses, and counts a null row as one of them: a
  // batch with a null that uses every entry but one reports that one too.
  // So a column keeps its dictionary only when its rows use every entry, in
  // a row group of one batch or of several. Each batch below holds no fewer
  // values than entries, and each but the last a null.
  const auto letters = utf8_column({"a", "m", "z"});
  const auto range_of = [](const std::vector<std::shared_ptr<arrow::Array>>& batches) {
    TempDir dir;
    int64_t rows = 0;
    for (const auto& column : batches) rows += column->length();
    fft::PartWriter writer(dir.path.string(), 0, rows);
    for (const auto& column : batches) writer.append(make_batch({"s"}, {column}));
    const auto raw = parquet::ParquetFileReader::OpenFile(writer.finish());
    REQUIRE(raw->metadata()->num_row_groups() == 1);
    REQUIRE(raw->metadata()->RowGroup(0)->num_rows() == rows);
    const auto statistics = raw->metadata()->RowGroup(0)->ColumnChunk(0)->statistics();
    REQUIRE(statistics->HasMinMax());
    return statistics->EncodeMin() + ".." + statistics->EncodeMax();
  };
  // Rows that use the entries in the order of the dictionary and stop
  // before its last entry.
  REQUIRE(range_of({dictionary_column(letters, {0, std::nullopt, 1, 0})}) == "a..m");
  // Rows that reach the last entry out of that order and never use the
  // first.
  REQUIRE(range_of({dictionary_column(letters, {2, std::nullopt, 1, 2})}) == "m..z");
  // A null row does not use the index stored in it, 0 here.
  REQUIRE(range_of({dictionary_column(letters, {std::nullopt, 1, 2, 1})}) == "m..z");
  // A slice reads the validity of its own rows: null, "z", "m", "z".
  REQUIRE(range_of({dictionary_column(letters, {0, std::nullopt, 2, 1, 2})->Slice(1)}) == "m..z");
  // Rows past the first 64 are read in their own place: "a" in row 0, "m" in
  // row 65 and "a" in row 66, every other row of 130 null. Null rows 1 and 2
  // store the indices of "m" and "z", so a check that read them in place of
  // rows 65 and 66 would find every entry in use.
  std::vector<std::optional<int32_t>> stored(130, 0);
  stored[1] = 1;
  stored[2] = 2;
  stored[65] = 1;
  auto validity = arrow::AllocateEmptyBitmap(130);
  REQUIRE(validity.ok());
  for (const int64_t row : {0, 65, 66}) arrow::bit_util::SetBit((*validity)->mutable_data(), row);
  const std::shared_ptr<arrow::Buffer> values = numeric_column<arrow::Int32Type>(stored)->data()->buffers[1];
  const auto long_indices = arrow::MakeArray(
      arrow::ArrayData::Make(arrow::int32(), 130, {std::shared_ptr<arrow::Buffer>(std::move(*validity)), values}, 127));
  const auto long_column = arrow::DictionaryArray::FromArrays(long_indices, letters);
  REQUIRE(long_column.ok());
  REQUIRE((*long_column)->ValidateFull().ok());
  REQUIRE(range_of({*long_column}) == "a..m");
  // A row group of two batches, neither of which uses the first entry.
  REQUIRE(range_of({dictionary_column(letters, {1, std::nullopt, 2, 1}),
                    dictionary_column(letters, {2, std::nullopt, 1, 2})}) == "m..z");
  // A batch without nulls, and so without a validity bitmap, shares one
  // dictionary with a batch that has a null: an entry it does not use would
  // reach the statistics of the other.
  const auto without_nulls = dictionary_column(utf8_column({"m", "z", "a"}), {0, 1, 0});
  REQUIRE(without_nulls->null_bitmap_data() == nullptr);
  REQUIRE(range_of({dictionary_column(utf8_column({"m", "z"}), {0, std::nullopt, 1}), without_nulls}) == "m..z");
}

TEST_CASE("PartWriter keeps a dictionary whose rows use every entry, with its numbering") {
  // The rows use the entries out of the order of the dictionary, which a
  // trim would renumber as "a", "m", "z".
  TempDir dir;
  fft::PartWriter writer(dir.path.string(), 0, 4);
  writer.append(make_batch({"s"}, {dictionary_column(utf8_column({"z", "a", "m"}), {1, std::nullopt, 2, 0})}));
  auto source = fft::open_source({writer.finish()});
  const fft::Batch batch = read_task(*source, 0);
  REQUIRE(entries_of(*batch.cols[0]) == Words{"z", "a", "m"});
  REQUIRE(row_values(*batch.cols[0]) == Words{"a", std::nullopt, "m", "z"});
}

TEST_CASE("PartWriter writes a dictionary column that cannot share one dictionary as it came") {
  // int8 indices count 127 entries, and the six batches bring 600 between
  // them, so Arrow's unifier refuses the column. The Parquet writer then
  // keeps the first batch's dictionary and writes the other five plain.
  TempDir dir;
  fft::PartWriter writer(dir.path.string(), 0, 600);
  std::vector<std::optional<std::string>> expected;
  for (int batch = 0; batch < 6; ++batch) {
    std::vector<std::optional<std::string>> entries;
    std::vector<std::optional<int8_t>> picks;
    for (int word = 0; word < 100; ++word) {
      entries.emplace_back("batch-" + std::to_string(batch) + "-word-" + std::to_string(word));
      picks.emplace_back(static_cast<int8_t>(word));
    }
    expected.insert(expected.end(), entries.begin(), entries.end());
    auto column = *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int8(), arrow::utf8()),
                                                      numeric_column<arrow::Int8Type>(picks), utf8_column(entries));
    writer.append(make_batch({"s"}, {column}));
  }
  const std::string output = writer.finish();
  const ChunkPages pages = chunk_pages(output, 0);
  REQUIRE(pages.dictionary_entries == 100);
  REQUIRE(pages.index_values == 100);
  REQUIRE(pages.plain_values == 500);
  REQUIRE(read_strings(output) == expected);

  // A dictionary that holds a null is refused by the unifier and then by the
  // Parquet writer, which refuses it in a row group of one batch too.
  for (const int batches : {1, 6}) {
    CAPTURE(batches);
    TempDir refused;
    fft::PartWriter null_entry(refused.path.string(), 0, 3 * batches);
    const auto append_and_finish = [&] {
      for (int batch = 0; batch < batches; ++batch) {
        auto column = *arrow::DictionaryArray::FromArrays(
            arrow::dictionary(arrow::int32(), arrow::utf8()), numeric_column<arrow::Int32Type>({0, 1, 2}),
            utf8_column({"a", std::nullopt, "batch-" + std::to_string(batch)}));
        null_entry.append(make_batch({"s"}, {column}));
      }
      null_entry.finish();
    };
    REQUIRE_THROWS_WITH(append_and_finish(), ContainsSubstring("null encoded in dictionary"));
    REQUIRE(std::filesystem::is_empty(refused.path));
  }
}

TEST_CASE("PartWriter does not read the dictionary index of a null row") {
  // A null row's index is whatever its producer left there: here the largest
  // int32, far outside the dictionary. Arrow's unifier maps every index
  // through a table as long as the dictionary, null rows included, so a
  // column with such a row is not unified: the first batch's dictionary
  // stays and the second batch, which brings another, is written plain.
  using Strings = std::vector<std::optional<std::string>>;
  const auto strings = [](const Strings& entries, const std::vector<std::optional<int64_t>>& rows) {
    return *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::utf8()),
                                               indices_with_garbage<arrow::Int32Type>(rows), utf8_column(entries));
  };
  TempDir dir;
  fft::PartWriter writer(dir.path.string(), 0, 6);
  writer.append(make_batch({"s"}, {strings({"a", "b"}, {0, std::nullopt, 1})}));
  writer.append(make_batch({"s"}, {strings({"c", "a"}, {1, std::nullopt, 0})}));
  std::string output = writer.finish();
  const Strings expected{"a", std::nullopt, "b", "a", std::nullopt, "c"};
  REQUIRE(read_strings(output) == expected);
  ChunkPages pages = chunk_pages(output, 0);
  REQUIRE(pages.dictionary_entries == 2);
  REQUIRE(pages.plain_values == 3);  // the second batch's rows, its null among them

  // The strings of a list hold such rows one level down. Each batch here is
  // one list of the same three strings.
  const auto list_of = [](const std::shared_ptr<arrow::Array>& values) {
    const auto offsets = numeric_column<arrow::Int32Type>({0, static_cast<int32_t>(values->length())});
    return *arrow::ListArray::FromArrays(*offsets, *values);
  };
  TempDir nested;
  fft::PartWriter lists(nested.path.string(), 0, 2);
  lists.append(make_batch({"s"}, {list_of(strings({"a", "b"}, {0, std::nullopt, 1}))}));
  lists.append(make_batch({"s"}, {list_of(strings({"c", "a"}, {1, std::nullopt, 0}))}));
  REQUIRE(read_strings(lists.finish()) == expected);

  // A batch of nulls alone can bring an empty dictionary. It has no index to
  // map, so the rows hold whatever they hold and the column is unified: the
  // row group keeps one dictionary.
  TempDir nulls_first;
  fft::PartWriter after_nulls(nulls_first.path.string(), 0, 4);
  after_nulls.append(make_batch({"s"}, {strings({}, {std::nullopt, std::nullopt})}));
  after_nulls.append(make_batch({"s"}, {strings({"a", "b"}, {1, 0})}));
  output = after_nulls.finish();
  const Strings expected_after_nulls{std::nullopt, std::nullopt, "b", "a"};
  REQUIRE(read_strings(output) == expected_after_nulls);
  pages = chunk_pages(output, 0);
  REQUIRE(pages.dictionary_entries == 2);
  REQUIRE(pages.plain_values == 0);
}

TEST_CASE("PartWriter holds at most 64 KiB of a part back from its file") {
  TempDir dir;
  const std::string output = part(dir, 0);
  // Each batch holds 4,096 rows or more, so each is a row group that its own
  // append hands to the Parquet writer. 7,500 doubles are 60,000 bytes of
  // page, which the buffer holds. The 32,768 bytes of 4,096 more do not fit
  // beside them, so they push the first row group out. 20,000 doubles are
  // 160,000 bytes.
  const std::vector<double> first = incompressible_doubles(7500, 1);
  const std::vector<double> second = incompressible_doubles(4096, 2);
  const std::vector<double> third = incompressible_doubles(20000, 3);
  fft::PartWriter writer(dir.path.string(), 0, 31596);
  writer.append(make_batch({"x"}, {f64_column(first)}));
  REQUIRE(std::filesystem::file_size(output + ".tmp") == 0u);
  writer.append(make_batch({"x"}, {f64_column(second)}));
  const auto after_second = std::filesystem::file_size(output + ".tmp");
  REQUIRE(after_second >= 60000u);  // the first row group, which the second pushed out
  REQUIRE(after_second < 68000u);   // the second row group is still held back
  writer.append(make_batch({"x"}, {f64_column(third)}));
  REQUIRE(std::filesystem::file_size(output + ".tmp") >= 252768u - 65536u);
  REQUIRE(writer.finish() == output);
  REQUIRE(std::filesystem::file_size(output) >= 252768u);

  auto source = fft::open_source({output});
  REQUIRE(source->task_rows() == std::vector<int64_t>{7500, 4096, 20000});
  std::vector<double> expected = first;
  expected.insert(expected.end(), second.begin(), second.end());
  expected.insert(expected.end(), third.begin(), third.end());
  std::vector<double> actual;
  for (std::size_t task = 0; task < source->plan_tasks().size(); ++task) {
    const fft::Batch batch = read_task(*source, task);
    const auto& values = static_cast<const arrow::DoubleArray&>(*batch.cols[0]);
    actual.insert(actual.end(), values.raw_values(), values.raw_values() + values.length());
  }
  REQUIRE(actual == expected);
}

TEST_CASE("PartWriter fails a part whose write the disk refuses, whichever call meets it, and publishes nothing") {
  TempDir dir;
  const std::string previous = fft::write_part(dir.path.string(), 0, make_batch({"x"}, {f64_column({7.0})}));
  const std::string published = file_contents(previous);
  const auto small = make_batch({"x"}, {f64_column({1.0, 2.0, 3.0})});
  const auto large = make_batch({"x"}, {f64_column(incompressible_doubles(20000, 4))});
  const auto nothing_left = [&] {
    REQUIRE_FALSE(std::filesystem::exists(previous + ".tmp"));
    REQUIRE(file_contents(previous) == published);
  };

  // A row group larger than the buffer reaches the file when the batch that
  // completes it is appended, so that append meets the refusal and the one
  // before it does not. A batch of 4,000 doubles waits, and the 5,000 that
  // follow make a row group of 72,000 bytes of page.
  const auto waiting = make_batch({"x"}, {f64_column(incompressible_doubles(4000, 5))});
  std::string immediate;
  {
    const auto completing = make_batch({"x"}, {f64_column(incompressible_doubles(5000, 6))});
    fft::PartWriter writer(dir.path.string(), 0, 9000);
    REQUIRE(error_under_file_size_limit(16, [&] { writer.append(waiting); }).empty());
    immediate = error_under_file_size_limit(16, [&] { writer.append(completing); });
    nothing_left();
    REQUIRE_THROWS_WITH(writer.finish(), ContainsSubstring("no longer active"));
  }
  REQUIRE_THAT(immediate, StartsWith(previous + ": "));
  REQUIRE_THAT(immediate, ContainsSubstring("File too large"));

  // A batch of 4,096 rows or more is a row group, so its own append meets
  // the refusal.
  {
    fft::PartWriter writer(dir.path.string(), 0, 20000);
    REQUIRE(error_under_file_size_limit(16, [&] { writer.append(large); }) == immediate);
    nothing_left();
  }

  // A batch that waits for its row group is written by finish, which meets
  // the same refusal.
  {
    fft::PartWriter writer(dir.path.string(), 0, 4000);
    REQUIRE(error_under_file_size_limit(16, [&] { writer.append(waiting); }).empty());
    REQUIRE(error_under_file_size_limit(16, [&] { writer.finish(); }) == immediate);
    nothing_left();
    REQUIRE_THROWS_WITH(writer.finish(), ContainsSubstring("no longer active"));
  }

  // A part smaller than the buffer reaches the file only when finish closes
  // it: append succeeds, and finish reports the same error and publishes
  // nothing.
  {
    fft::PartWriter writer(dir.path.string(), 0, 3);
    REQUIRE(error_under_file_size_limit(16, [&] { writer.append(small); }).empty());
    REQUIRE(error_under_file_size_limit(16, [&] { writer.finish(); }) == immediate);
    nothing_left();
    REQUIRE_THROWS_WITH(writer.finish(), ContainsSubstring("no longer active"));
    writer.abandon();
    nothing_left();
  }

  // A writer dropped while its buffer holds bytes the file cannot take
  // removes its temporary file and raises nothing.
  REQUIRE(error_under_file_size_limit(16, [&] {
            fft::PartWriter writer(dir.path.string(), 1, 3);
            writer.append(small);
          }).empty());
  REQUIRE_FALSE(std::filesystem::exists(part(dir, 1)));
  REQUIRE_FALSE(std::filesystem::exists(part(dir, 1) + ".tmp"));

  // With the limit lifted the same part is written and published.
  auto source = fft::open_source({fft::write_part(dir.path.string(), 0, small)});
  REQUIRE(source->task_rows() == std::vector<int64_t>{3});
}

TEST_CASE("a part of numbers ends a dictionary of 8-byte values at 248 KiB and writes the rest plain") {
  TempDir dir;
  constexpr int64_t kRows = 65536;
  const auto distinct = [](int64_t row) { return row * 1'000'003 - 40'000'000'000; };

  // Every value distinct: 248 KiB is 31,744 entries, and the hash table of
  // Arrow's encoder would grow at the 32,768th.
  const std::string path = fft::write_part(
      dir.path.string(), 0,
      make_batch({"id", "x"}, {i64_column(kRows, distinct),
                               f64_column(incompressible_doubles(static_cast<std::size_t>(kRows), 5))}));
  const ChunkPages pages = chunk_pages(path, 0);
  REQUIRE(pages.dictionary_entries >= 31744);
  REQUIRE(pages.dictionary_entries < 32768);
  REQUIRE(pages.index_values == pages.dictionary_entries);  // each row until then added an entry
  REQUIRE(pages.plain_values == kRows - pages.dictionary_entries);
  auto source = fft::open_source({path});
  const fft::Batch batch = read_task(*source, 0);
  REQUIRE(batch.rows == kRows);
  const auto& ids = static_cast<const arrow::Int64Array&>(*batch.cols[0]);
  for (int64_t row = 0; row < kRows; ++row) {
    if (ids.Value(row) != distinct(row)) FAIL("row " << row << " holds " << ids.Value(row));
  }

  // The limit is exact: 31,743 distinct values are 8 bytes short of it and
  // keep their dictionary for every row, and 31,744 reach it. The distinct
  // values come first, so rows are left to write once the limit is met.
  for (const int64_t entries : {31743, 31744}) {
    CAPTURE(entries);
    const auto column = i64_column(kRows, [&](int64_t row) { return row < entries ? distinct(row) : distinct(0); });
    const ChunkPages boundary = chunk_pages(fft::write_part(dir.path.string(), 1, make_batch({"id"}, {column})), 0);
    REQUIRE(boundary.dictionary_entries == entries);
    REQUIRE(boundary.index_values + boundary.plain_values == kRows);
    REQUIRE((boundary.plain_values > 0) == (entries == 31744));
  }
}

TEST_CASE("the dictionary limit is lowered only for a part of numbers, bools, times and dictionaries of text") {
  TempDir dir;
  // One row group of distinct 8-byte values, enough of them to pass 248 KiB.
  constexpr int64_t kRows = 34000;
  const auto id = i64_column(kRows, [](int64_t row) { return row * 1'000'003; });
  const auto small32 = cycling_column<arrow::Int32Type>(kRows);
  const auto small64 = cycling_column<arrow::Int64Type>(kRows);
  // 20,000 strings of 20 bytes: a dictionary of 480,000 bytes, past the limit.
  std::vector<std::optional<std::string>> words;
  std::vector<std::optional<int32_t>> word_of_row;
  for (int32_t word = 0; word < 20000; ++word) words.emplace_back("word-" + std::to_string(100'000'000'000'000 + word));
  for (int64_t row = 0; row < kRows; ++row) word_of_row.emplace_back(static_cast<int32_t>(row % 20000));
  const auto text =
      *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::utf8()),
                                          numeric_column<arrow::Int32Type>(word_of_row), utf8_column(words));

  std::vector<std::optional<bool>> flags;
  for (int64_t row = 0; row < kRows; ++row) flags.emplace_back(row % 3 == 0);
  const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>> lowered{
      {"i8", cycling_column<arrow::Int8Type>(kRows)},
      {"i16", cycling_column<arrow::Int16Type>(kRows)},
      {"i32", small32},
      {"i64", small64},
      {"u8", cycling_column<arrow::UInt8Type>(kRows)},
      {"u16", cycling_column<arrow::UInt16Type>(kRows)},
      {"u32", cycling_column<arrow::UInt32Type>(kRows)},
      {"u64", cycling_column<arrow::UInt64Type>(kRows)},
      {"f16", cycling_column<arrow::HalfFloatType>(kRows)},
      {"f32", cycling_column<arrow::FloatType>(kRows)},
      {"f64", cycling_column<arrow::DoubleType>(kRows)},
      {"bool", bool_column(flags)},
      {"date32", cycling_column<arrow::Date32Type>(kRows)},
      {"date64", *small64->View(arrow::date64())},
      {"time32", *small32->View(arrow::time32(arrow::TimeUnit::MILLI))},
      {"time64", *small64->View(arrow::time64(arrow::TimeUnit::MICRO))},
      {"timestamp", *small64->View(arrow::timestamp(arrow::TimeUnit::MICRO))},
      {"duration", *small64->View(arrow::duration(arrow::TimeUnit::MICRO))},
      {"dictionary of utf8", text},
  };
  for (const auto& [name, column] : lowered) {
    CAPTURE(name);
    const std::string path = fft::write_part(dir.path.string(), 0, make_batch({"id", "other"}, {id, column}));
    const ChunkPages pages = chunk_pages(path, 0);
    REQUIRE(pages.dictionary_entries >= 31744);
    REQUIRE(pages.dictionary_entries < 32768);
    REQUIRE(pages.plain_values == kRows - pages.dictionary_entries);
  }
  // The dictionary of text is written as the dictionary it is, though it is
  // larger than the limit that stopped the integers beside it.
  const ChunkPages text_pages =
      chunk_pages(fft::write_part(dir.path.string(), 0, make_batch({"id", "other"}, {id, text})), 1);
  REQUIRE(text_pages.dictionary_entries == 20000);
  REQUIRE(text_pages.index_values == kRows);
  REQUIRE(text_pages.plain_values == 0);

  // Any other column keeps Arrow's 1 MiB for the whole part: its own
  // dictionary can be worth more than 248 KiB. It does so wherever it
  // stands, after the integers or before them.
  std::vector<std::optional<std::string>> strings;
  for (int64_t row = 0; row < kRows; ++row) strings.emplace_back("s" + std::to_string(row % 7));
  arrow::Decimal128Builder decimals(arrow::decimal128(38, 4));
  arrow::ListBuilder lists(arrow::default_memory_pool(), std::make_shared<arrow::Int64Builder>());
  auto& elements = static_cast<arrow::Int64Builder&>(*lists.value_builder());
  for (int64_t row = 0; row < kRows; ++row) {
    (void)decimals.Append(arrow::Decimal128(row % 7));
    (void)lists.Append();
    (void)elements.Append(row % 7);
  }
  const std::vector<std::pair<std::string, std::shared_ptr<arrow::Array>>> kept{
      {"utf8", utf8_column(strings)},
      {"decimal", *decimals.Finish()},
      {"list of i64", *lists.Finish()},
      {"dictionary of i64",
       *arrow::DictionaryArray::FromArrays(arrow::dictionary(arrow::int32(), arrow::int64()), small32,
                                           numeric_column<arrow::Int64Type>({10, 11, 12, 13, 14, 15, 16}))},
  };
  for (const auto& [name, column] : kept) {
    CAPTURE(name);
    for (const bool other_first : {false, true}) {
      CAPTURE(other_first);
      const fft::Batch batch =
          other_first ? make_batch({"other", "id"}, {column, id}) : make_batch({"id", "other"}, {id, column});
      const ChunkPages pages = chunk_pages(fft::write_part(dir.path.string(), 0, batch), other_first ? 1 : 0);
      REQUIRE(pages.dictionary_entries == kRows);
      REQUIRE(pages.index_values == kRows);
      REQUIRE(pages.plain_values == 0);
    }
  }
}

TEST_CASE("MemmapSink lays out packed records and writes tasks at their offsets in any order") {
  TempDir dir;
  const fft::Schema schema{{{"a", "i32"}, {"b", "f64"}, {"c", "bool"}}};
  // A 16-byte chunk holds one 13-byte record, so the two-row task is written
  // in two pieces.
  fft::MemmapSink sink(dir.path.string(), schema, {2, 1}, 16);
  REQUIRE(std::filesystem::exists(fft::MemmapSink::temp_path(dir.path.string())));
  REQUIRE_FALSE(std::filesystem::exists(fft::MemmapSink::data_path(dir.path.string())));
  // Task 1 first: the offset comes from the plan, not from arrival order.
  sink.write(
      1, make_batch({"a", "b", "c"}, {numeric_column<arrow::Int32Type>({3}), f64_column({0.5}), bool_column({true})}));
  sink.write(
      0, make_batch({"c", "b", "a"},  // column order in the batch does not matter
                    {bool_column({false, true}), f64_column({1.5, 2.5}), numeric_column<arrow::Int32Type>({1, 2})}));
  const std::string index_path = sink.finish();

  const std::string data = fft::MemmapSink::data_path(dir.path.string());
  REQUIRE_FALSE(std::filesystem::exists(fft::MemmapSink::temp_path(dir.path.string())));
  REQUIRE(std::filesystem::file_size(data) == 3 * 13);
  std::ifstream file(data, std::ios::binary);
  std::vector<char> bytes(3 * 13);
  file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  auto record = [&](std::size_t row) {
    int32_t a = 0;
    double b = 0;
    std::memcpy(&a, bytes.data() + row * 13, 4);
    std::memcpy(&b, bytes.data() + row * 13 + 4, 8);
    return std::tuple{a, b, bytes[row * 13 + 12]};
  };
  REQUIRE(record(0) == std::tuple{int32_t{1}, 1.5, char{0}});
  REQUIRE(record(1) == std::tuple{int32_t{2}, 2.5, char{1}});
  REQUIRE(record(2) == std::tuple{int32_t{3}, 0.5, char{1}});

  nlohmann::json index = nlohmann::json::parse(std::ifstream(index_path));
  REQUIRE(index.at("rows") == 3);
  REQUIRE(index.at("itemsize") == 13);
  REQUIRE(index.at("columns").at(1) ==
          nlohmann::json({{"name", "b"}, {"dtype", "float64"}, {"size", 1}, {"offset", 4}}));
}

TEST_CASE("MemmapSink refuses strings, nulls, and mismatched types, and a failed run keeps the previous output") {
  TempDir dir;
  const std::string data = fft::MemmapSink::data_path(dir.path.string());
  const std::string temp = fft::MemmapSink::temp_path(dir.path.string());
  REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"s", "utf8"}}}, {1})),
                      ContainsSubstring("cast or encode strings"));
  REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"t", "date32[day]"}}}, {1})),
                      ContainsSubstring("cannot be written to a memmap"));
  REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"w", "duration[ms]"}}}, {1})),
                      ContainsSubstring("is duration[ms]; cast it to an integer before writing a memmap"));
  REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"w", "duration[ms][2]"}}}, {1})),
                      ContainsSubstring("is duration[ms][2], which cannot be written to a memmap"));
  REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"e", "f32[0]"}}}, {1})),
                      ContainsSubstring("cannot be written to a memmap"));
  REQUIRE(std::filesystem::is_empty(dir.path));

  {
    fft::MemmapSink first(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {1});
    first.write(0, make_batch({"a"}, {numeric_column<arrow::Int32Type>({7})}));
    first.finish();
  }
  fft::MemmapSink sink(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {2, 2});
  REQUIRE(std::filesystem::exists(temp));
  REQUIRE(std::filesystem::file_size(data) == 4);  // the previous output is untouched while a run is open
  REQUIRE_THROWS_WITH(sink.write(1, make_batch({"a"}, {numeric_column<arrow::Int32Type>({1, std::nullopt})})),
                      ContainsSubstring("has a null at row 3"));
  REQUIRE_THROWS_WITH(sink.write(0, make_batch({"a"}, {f64_column({1.0, 2.0})})), ContainsSubstring("expected i32"));
  REQUIRE_THROWS_WITH(sink.write(0, make_batch({"a"}, {numeric_column<arrow::Int32Type>({1})})),
                      ContainsSubstring("produced 1 rows, expected 2"));
  sink.abandon();
  REQUIRE_FALSE(std::filesystem::exists(temp));
  REQUIRE(std::filesystem::file_size(data) == 4);
  REQUIRE(std::filesystem::exists(fft::MemmapSink::index_path(dir.path.string())));
}

TEST_CASE("MemmapSink removes unpublished output on ordinary scope exit and exception unwinding") {
  for (bool unwind : {false, true}) {
    TempDir dir;
    const auto run = [&] {
      fft::MemmapSink sink(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {1});
      sink.write(0, make_batch({"a"}, {numeric_column<arrow::Int32Type>({7})}));
      REQUIRE(std::filesystem::exists(fft::MemmapSink::temp_path(dir.path.string())));
      if (unwind) throw fft::Error("caller failed after writing");
    };
    if (unwind) {
      REQUIRE_THROWS_WITH(run(), "caller failed after writing");
    } else {
      REQUIRE_NOTHROW(run());
    }
    REQUIRE(std::filesystem::is_empty(dir.path));
  }
}

TEST_CASE("MemmapSink rolls back a constructor failure after opening its temporary") {
  TempDir dir;
  // An exclusive open can only create a regular file. Refuse its
  // preallocation after that open, when the sink owns the temporary.
  const auto message = error_under_file_size_limit(
      16, [&] { fft::MemmapSink sink(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {5}); });
  REQUIRE_THAT(message, ContainsSubstring("cannot preallocate"));
  REQUIRE(std::filesystem::is_empty(dir.path));
}

// A killed run leaves its temporaries behind. Another process may still be
// writing them, so the next run removes neither.
TEST_CASE("MemmapSink refuses a temporary that is in use before it writes a row, and says what to do") {
  const std::string advice =
      ": cannot create, because another run is writing it or a killed one left it (remove it if no run is using it): ";
  const fft::Schema schema{{{"a", "i32"}}};
  for (const std::string name : {"data.mmap.tmp", "index.json.tmp"}) {
    CAPTURE(name);
    TempDir dir;
    const std::string leftover = dir.path.string() + "/" + name;
    std::ofstream(leftover) << "leftover";
    // REGRESSION: a leftover index temporary was found only by finish(),
    // which then threw away every row the run had written.
    REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), schema, {1})),
                        Equals(leftover + advice + std::strerror(EEXIST)));
    REQUIRE(file_contents(leftover) == "leftover");
    REQUIRE(std::distance(std::filesystem::directory_iterator(dir.path), {}) == 1);
    std::filesystem::remove(leftover);
    fft::MemmapSink sink(dir.path.string(), schema, {1});
    sink.write(0, make_batch({"a"}, {numeric_column<arrow::Int32Type>({7})}));
    REQUIRE_NOTHROW(sink.finish());
  }
}

// An I/O error names the path and ends with the system's text for the
// error. Exclusive creation reports EEXIST for an occupied name, and
// renaming a file over a directory reports EISDIR on Linux and macOS.
TEST_CASE("MemmapSink errors end with the system's text for the error") {
  const std::string is_a_directory = std::strerror(EISDIR);
  {
    TempDir dir;
    const auto temp = fft::MemmapSink::temp_path(dir.path.string());
    REQUIRE(::mkfifo(temp.c_str(), 0600) == 0);
    REQUIRE_THROWS_WITH((fft::MemmapSink(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {1})),
                        StartsWith(temp + ": cannot create, ") && EndsWith(std::string(": ") + std::strerror(EEXIST)));
    REQUIRE(std::filesystem::is_fifo(temp));
  }
  TempDir dir;
  const auto index = fft::MemmapSink::index_path(dir.path.string());
  REQUIRE(std::filesystem::create_directory(index));
  fft::MemmapSink sink(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {1});
  sink.write(0, make_batch({"a"}, {numeric_column<arrow::Int32Type>({7})}));
  REQUIRE_THROWS_WITH(sink.finish(), Equals(index + ": " + is_a_directory));
}

TEST_CASE("MemmapSink cleans a metadata serialization failure before leaving scope") {
  TempDir dir;
  const auto data = fft::MemmapSink::data_path(dir.path.string());
  const auto index = fft::MemmapSink::index_path(dir.path.string());
  {
    fft::MemmapSink previous(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {1});
    previous.write(0, make_batch({"a"}, {numeric_column<arrow::Int32Type>({7})}));
    previous.finish();
  }
  const auto previous_data = file_contents(data);
  const auto previous_index = file_contents(index);
  // JSON accepts the string as a value but rejects its encoding when dumped.
  // This exercises a non-I/O exception without changing the global allocator.
  const std::string invalid_name(1, '\xff');
  fft::MemmapSink sink(dir.path.string(), fft::Schema{{{invalid_name, "i32"}}}, {1});
  sink.write(0, make_batch({invalid_name}, {numeric_column<arrow::Int32Type>({99})}));
  REQUIRE_THROWS_AS(sink.finish(), nlohmann::json::type_error);
  REQUIRE_FALSE(std::filesystem::exists(fft::MemmapSink::temp_path(dir.path.string())));
  REQUIRE_FALSE(std::filesystem::exists(index + ".tmp"));
  REQUIRE(file_contents(data) == previous_data);
  REQUIRE(file_contents(index) == previous_index);
  REQUIRE_THROWS_WITH(sink.finish(), ContainsSubstring("no longer active"));
}

TEST_CASE("MemmapSink finished owners do not remove a later writer's temporary") {
  TempDir dir;
  const fft::Schema schema{{{"a", "i32"}}};
  const auto temp = fft::MemmapSink::temp_path(dir.path.string());
  const auto data = fft::MemmapSink::data_path(dir.path.string());
  auto finished = std::make_unique<fft::MemmapSink>(dir.path.string(), schema, std::vector<int64_t>{1});
  finished->write(0, make_batch({"a"}, {numeric_column<arrow::Int32Type>({7})}));
  const auto index = finished->finish();
  const auto first_data = file_contents(data);
  REQUIRE(finished->finish() == index);

  fft::MemmapSink later(dir.path.string(), schema, {1});
  const auto next_batch = make_batch({"a"}, {numeric_column<arrow::Int32Type>({99})});
  later.write(0, next_batch);
  const auto later_data = file_contents(temp);
  REQUIRE(finished->finish() == index);
  finished->abandon();
  REQUIRE(file_contents(temp) == later_data);
  REQUIRE(file_contents(data) == first_data);
  finished.reset();
  REQUIRE(file_contents(temp) == later_data);
  REQUIRE(file_contents(data) == first_data);
  REQUIRE(later.finish() == index);
  REQUIRE(file_contents(data) == later_data);
}

TEST_CASE("MemmapSink abandonment is final and removes only acquired temporaries") {
  TempDir dir;
  const auto temp = fft::MemmapSink::temp_path(dir.path.string());
  const auto index_temp = fft::MemmapSink::index_path(dir.path.string()) + ".tmp";
  const auto batch = make_batch({"a"}, {numeric_column<arrow::Int32Type>({7})});
  {
    fft::MemmapSink sink(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {1});
    std::ofstream(index_temp) << "unowned index temporary";
    sink.abandon();
    sink.abandon();
    REQUIRE_FALSE(std::filesystem::exists(temp));
    REQUIRE(file_contents(index_temp) == "unowned index temporary");
    REQUIRE_THROWS_WITH(sink.write(0, batch), ContainsSubstring("no longer active"));
    REQUIRE_THROWS_WITH(sink.finish(), ContainsSubstring("no longer active"));
  }
  REQUIRE(file_contents(index_temp) == "unowned index temporary");
  REQUIRE_FALSE(std::filesystem::exists(fft::MemmapSink::data_path(dir.path.string())));
  REQUIRE_FALSE(std::filesystem::exists(fft::MemmapSink::index_path(dir.path.string())));
}

TEST_CASE("MemmapSink rejects invalid dimensions before acquiring output files") {
  TempDir dir;
  const auto output = (dir.path / "not-created").string();
  const int64_t maximum = std::numeric_limits<int64_t>::max();
  const fft::Schema scalar{{{"a", "i8"}}};
  REQUIRE_THROWS_WITH((fft::MemmapSink(output, scalar, {-1})), ContainsSubstring("negative"));
  REQUIRE_FALSE(std::filesystem::exists(output));
  REQUIRE_THROWS_WITH((fft::MemmapSink(output, scalar, {maximum, 1})), ContainsSubstring("row count"));
  REQUIRE_FALSE(std::filesystem::exists(output));
  REQUIRE_THROWS_WITH((fft::MemmapSink(output, fft::Schema{{{"a", "i64"}}}, {maximum / 8 + 1})),
                      ContainsSubstring("file size"));
  REQUIRE_FALSE(std::filesystem::exists(output));
  REQUIRE_THROWS_WITH((fft::MemmapSink(output, fft::Schema{{{"a", "f32[00]"}}}, {1})),
                      ContainsSubstring("cannot be written to a memmap"));
  REQUIRE_FALSE(std::filesystem::exists(output));
}

TEST_CASE("MemmapSink publication failures clean owned temporaries and preserve unowned paths") {
  for (const std::string blocked : {"data.mmap", "index.json", "index.json.tmp"}) {
    CAPTURE(blocked);
    TempDir dir;
    const auto data = fft::MemmapSink::data_path(dir.path.string());
    const auto index = fft::MemmapSink::index_path(dir.path.string());
    const auto obstruction = dir.path / blocked;
    fft::MemmapSink sink(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {1});
    sink.write(0, make_batch({"a"}, {numeric_column<arrow::Int32Type>({7})}));
    std::filesystem::create_directory(obstruction);
    std::ofstream(obstruction / "marker") << "unowned";
    REQUIRE_THROWS_AS(sink.finish(), fft::Error);
    REQUIRE_FALSE(std::filesystem::exists(fft::MemmapSink::temp_path(dir.path.string())));
    REQUIRE(file_contents(obstruction / "marker") == "unowned");
    if (blocked != "index.json.tmp") REQUIRE_FALSE(std::filesystem::exists(index + ".tmp"));
    if (blocked == "index.json") {
      // Data was already published when the second rename failed.
      REQUIRE(std::filesystem::file_size(data) == sizeof(int32_t));
    } else if (blocked == "data.mmap") {
      REQUIRE_FALSE(std::filesystem::exists(index));
    } else {
      REQUIRE_FALSE(std::filesystem::exists(data));
      REQUIRE_FALSE(std::filesystem::exists(index));
    }
    REQUIRE_THROWS_WITH(sink.finish(), ContainsSubstring("no longer active"));
  }
}

TEST_CASE("MemmapSink writes task slices at fixed offsets with unchanged packed bytes") {
  TempDir slices, whole;
  const fft::Schema schema{{{"n", "i32"}, {"flag", "bool"}}};
  const auto numbers = numeric_column<arrow::Int32Type>({10, 11, 12, 13, 14});
  const auto flags = bool_column({false, true, false, true, true});
  const auto batch = [&](int64_t first, int64_t count) {
    return make_batch({"flag", "n"}, {flags->Slice(first, count), numbers->Slice(first, count)});
  };
  fft::MemmapSink sliced(slices.path.string(), schema, {3, 2, 0}, 6);
  sliced.write_slice(1, 1, batch(4, 1));
  sliced.write_slice(0, 2, batch(2, 1));
  sliced.write_slice(1, 0, batch(3, 1));
  sliced.write_slice(0, 0, batch(0, 2));
  sliced.write_slice(2, 0, batch(5, 0));
  const auto sliced_index = sliced.finish();
  fft::MemmapSink reference(whole.path.string(), schema, {3, 2, 0}, 6);
  reference.write(0, batch(0, 3));
  reference.write(1, batch(3, 2));
  reference.write(2, batch(5, 0));
  const auto whole_index = reference.finish();
  REQUIRE(nlohmann::json::parse(std::ifstream(sliced_index)) == nlohmann::json::parse(std::ifstream(whole_index)));
  std::ifstream actual_file(fft::MemmapSink::data_path(slices.path.string()), std::ios::binary);
  std::ifstream expected_file(fft::MemmapSink::data_path(whole.path.string()), std::ios::binary);
  std::vector<char> actual(25), expected(25);
  actual_file.read(actual.data(), static_cast<std::streamsize>(actual.size()));
  expected_file.read(expected.data(), static_cast<std::streamsize>(expected.size()));
  REQUIRE(actual_file.gcount() == 25);
  REQUIRE(expected_file.gcount() == 25);
  REQUIRE(actual == expected);
  REQUIRE_THROWS_WITH(sliced.write_slice(0, 0, batch(0, 1)), ContainsSubstring("no longer active"));
}

TEST_CASE("MemmapSink slice validation preserves absolute null rows and task boundaries") {
  TempDir dir;
  fft::MemmapSink sink(dir.path.string(), fft::Schema{{{"a", "i32"}}}, {2, 3});
  auto one = make_batch({"a"}, {numeric_column<arrow::Int32Type>({1})});
  REQUIRE_THROWS_WITH(sink.write_slice(2, 0, one), ContainsSubstring("task index out of range"));
  REQUIRE_THROWS_WITH(sink.write_slice(0, -1, one), ContainsSubstring("outside task"));
  REQUIRE_THROWS_WITH(sink.write_slice(0, 2, one), ContainsSubstring("outside task"));
  REQUIRE_THROWS_WITH(sink.write_slice(1, 3, one), ContainsSubstring("outside task"));
  auto short_column = one;
  short_column.rows = 2;
  REQUIRE_THROWS_WITH(sink.write_slice(1, 0, short_column), ContainsSubstring("length differs"));
  REQUIRE_THROWS_WITH(sink.write_slice(1, 1, make_batch({"a"}, {numeric_column<arrow::Int32Type>({1, std::nullopt})})),
                      ContainsSubstring("has a null at row 4"));
  REQUIRE_THROWS_WITH(sink.write_slice(1, 0, make_batch({"a"}, {f64_column({1.0})})),
                      ContainsSubstring("expected i32"));
  sink.abandon();
  REQUIRE_FALSE(std::filesystem::exists(fft::MemmapSink::temp_path(dir.path.string())));
  REQUIRE_FALSE(std::filesystem::exists(fft::MemmapSink::data_path(dir.path.string())));
  TempDir lists;
  fft::MemmapSink list_sink(lists.path.string(), fft::Schema{{{"v", "i16[2]"}}}, {2, 3});
  auto child = numeric_column<arrow::Int16Type>({99, 98, 1, 2, 3, std::nullopt})->Slice(2, 4);
  auto array = arrow::FixedSizeListArray::FromArrays(child, 2);
  REQUIRE(array.ok());
  REQUIRE_THROWS_WITH(list_sink.write_slice(1, 1, make_batch({"v"}, {*array})),
                      ContainsSubstring("has a null at row 4"));
  list_sink.abandon();
}

TEST_CASE("MemmapSink contiguous list writes respect child and parent offsets across tiny chunks") {
  TempDir dir;
  auto child = numeric_column<arrow::Int16Type>({99, 98, 1, 2, 3, 4, 5, 6, 7, 8, 97, 96})->Slice(2, 8);
  auto lists = arrow::FixedSizeListArray::FromArrays(child, 2);
  REQUIRE(lists.ok());
  auto parent = (*lists)->Slice(1, 3);
  REQUIRE(parent->offset() == 1);
  REQUIRE(static_cast<const arrow::FixedSizeListArray&>(*parent).values()->offset() == 2);
  fft::MemmapSink sink(dir.path.string(), fft::Schema{{{"vector", "i16[2]"}}}, {3}, 5);
  sink.write_slice(0, 2, make_batch({"vector"}, {parent->Slice(2, 1)}));
  sink.write_slice(0, 0, make_batch({"vector"}, {parent->Slice(0, 2)}));
  sink.finish();
  std::ifstream file(fft::MemmapSink::data_path(dir.path.string()), std::ios::binary);
  const std::vector<int16_t> expected{3, 4, 5, 6, 7, 8};
  std::vector<char> bytes(expected.size() * sizeof(int16_t));
  file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  REQUIRE(file.gcount() == static_cast<std::streamsize>(bytes.size()));
  REQUIRE(std::memcmp(bytes.data(), expected.data(), bytes.size()) == 0);
  REQUIRE(std::filesystem::file_size(fft::MemmapSink::data_path(dir.path.string())) == bytes.size());
}

TEST_CASE("mismatched schemas across files name the difference") {
  TempDir dir;
  fft::write_part(dir.path.string(), 0, make_batch({"device", "price"}, {utf8_column({"mob"}), f64_column({1.0})}));
  fft::write_part(dir.path.string(), 1, make_batch({"device", "price"}, {f64_column({1.0}), f64_column({1.0})}));
  fft::write_part(dir.path.string(), 2, make_batch({"device"}, {utf8_column({"mob"})}));
  fft::write_part(dir.path.string(), 3, make_batch({"price", "device"}, {f64_column({1.0}), utf8_column({"mob"})}));
  fft::write_part(
      dir.path.string(), 4,
      make_batch({"device", "price", "more"}, {utf8_column({"mob"}), f64_column({1.0}), f64_column({2.0})}));

  REQUIRE_THROWS_WITH(fft::open_source({part(dir, 0), part(dir, 1)}), ContainsSubstring("'device' is f64 but"));
  REQUIRE_THROWS_WITH(fft::open_source({part(dir, 0), part(dir, 2)}), ContainsSubstring("'price' is missing"));
  REQUIRE_THROWS_WITH(fft::open_source({part(dir, 0), part(dir, 3)}), ContainsSubstring("same order"));
  REQUIRE_THROWS_WITH(fft::open_source({part(dir, 0), part(dir, 4)}), ContainsSubstring("'more' is not present"));
}

TEST_CASE("parallel metadata preparation retains ordered file tasks and row counts") {
  TempDir dir;
  std::vector<std::string> paths;
  std::vector<int64_t> rows;
  for (std::size_t file = 0; file < 20; ++file) {
    rows.push_back(static_cast<int64_t>(file % 4));
    paths.push_back(
        fft::write_part(dir.path.string(), file,
                        make_batch({"x"}, {f64_column(std::vector<double>(file % 4, static_cast<double>(file)))})));
  }
  for (const unsigned workers : {1U, 4U, 64U}) {
    auto source = fft::open_source(paths, workers);
    REQUIRE(source->task_rows() == rows);
    REQUIRE(source->plan_tasks().size() == paths.size());
    for (std::size_t index = 0; index < paths.size(); ++index) {
      const auto& task = source->plan_tasks()[index];
      REQUIRE(task.file == index);
      REQUIRE(task.row_group == 0);
      auto batch = read_task(*source, index);
      REQUIRE(batch.rows == rows[index]);
      if (batch.rows > 0)
        REQUIRE(static_cast<const arrow::DoubleArray&>(*batch.cols[0]).Value(0) == static_cast<double>(index));
    }
  }
}

TEST_CASE("parallel metadata errors preserve schema, parse, and prior magic-check precedence") {
  TempDir dir;
  std::vector<std::string> paths;
  for (std::size_t file = 0; file < 20; ++file) {
    paths.push_back(fft::write_part(dir.path.string(), file, make_batch({"x"}, {f64_column({1.0})})));
  }
  fft::write_part(dir.path.string(), 1, make_batch({"x"}, {utf8_column({"wrong-type"})}));
  std::ofstream(paths[2], std::ios::binary) << "PAR1broken-footer";
  const auto error = [&](unsigned workers) {
    try {
      (void)fft::open_source(paths, workers);
    } catch (const fft::Error& failure) {
      return std::string(failure.what());
    }
    return std::string();
  };
  const auto schema_error = error(1);
  REQUIRE_THAT(schema_error, ContainsSubstring(paths[1] + ": column 'x' is utf8 but"));
  REQUIRE(error(4) == schema_error);
  std::swap(paths[1], paths[2]);
  const auto parse_error = error(1);
  REQUIRE_THAT(parse_error, ContainsSubstring(paths[1]));
  REQUIRE(parse_error != schema_error);
  REQUIRE(error(4) == parse_error);
  std::ofstream(paths.back(), std::ios::binary) << "not parquet";
  const auto magic_error = error(1);
  REQUIRE_THAT(magic_error, ContainsSubstring(paths.back() + ": has a .parquet extension but is not a Parquet file"));
  REQUIRE(error(4) == magic_error);
}

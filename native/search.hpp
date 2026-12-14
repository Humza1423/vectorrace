#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vr {
using Row = std::size_t;
using Scored = std::pair<Row, double>;
struct Result {
    std::vector<Scored> hits, routes, visits;
    Row candidates = 0;
    double microseconds = 0;
};

class Index {
public:
    // The caller assigns row IDs in ascending UTF-8 order to break ties.
    Index(std::vector<float> rows, Row dimensions, const std::string &metric,
          Row lists, Row iterations, std::uint64_t seed);
    // probes == 0 selects the independent full scan. trace_limit == 0 disables tracing.
    Result search(std::vector<float> query, Row k, Row probes, Row trace_limit = 0) const;
    Row bytes() const;
    const std::vector<Row>& assignments() const { return assigned; }
    std::vector<Row> sizes() const;

private:
    struct AlignedFree { void operator()(float* ptr) const; };
    Row n, d, stride;
    bool cosine, l2;
    std::unique_ptr<float[], AlignedFree> data;
    std::vector<float> centers;
    std::vector<std::vector<Row>> postings;
    std::vector<Row> assigned;
    const float* at(Row id) const { return data.get() + id * stride; }
    const float* center(Row list) const { return centers.data() + list * d; }
    double cost(const float* a, const float* b) const;
    void train(Row iterations, std::uint64_t seed);
};
}

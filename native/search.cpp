#include "search.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>

namespace vr {
using Clock = std::chrono::steady_clock;
using Key = std::pair<double, Row>; // lower cost first, then stable row number

void Index::AlignedFree::operator()(float* ptr) const {
    ::operator delete[](ptr, std::align_val_t{64});
}

static void prepare(float *v, Row count, bool normalize) {
    double norm = 0;
    for (Row j=0; j<count; ++j) {
        if (!std::isfinite(v[j])) throw std::invalid_argument("Nonfinite FP32 value");
        norm += double(v[j]) * v[j];
    }
    if (!normalize) return;
    if (norm == 0) throw std::invalid_argument("Undefined cosine for a zero vector");
    norm = std::sqrt(norm);
    for (Row j=0; j<count; ++j) v[j] = float(v[j] / norm);
}

Index::Index(std::vector<float> rows, Row dims, const std::string &metric,
             Row lists, Row iterations, std::uint64_t seed)
    : n(dims ? rows.size() / dims : 0), d(dims), stride((dims+15)/16*16),
      cosine(metric=="cosine"), l2(metric=="l2") {
    if (!n || !d || !stride || rows.size()%d || lists>n || !lists || !iterations ||
        n > std::numeric_limits<Row>::max()/stride/sizeof(float))
        throw std::invalid_argument("Invalid index dimensions or training limits");
    if (!cosine && !l2 && metric!="ip") throw std::invalid_argument("Unsupported metric");
    data.reset(static_cast<float*>(::operator new[](sizeof(float)*stride*n, std::align_val_t{64})));
    for (Row i=0;i<n;++i) {
        std::copy_n(rows.data()+i*d, d, data.get()+i*stride);
        prepare(data.get()+i*stride, d, cosine);
    }
    centers.resize(lists*d);
    postings.resize(lists);
    assigned.resize(n);
    train(iterations, seed);
}

double Index::cost(const float *a, const float *b) const {
    double total = 0;
    if (l2) {
        for (Row j=0;j<d;++j) {
            double delta = double(a[j])-b[j];
            total += delta*delta;
        }
    } else {
        for (Row j=0;j<d;++j) total -= double(a[j])*b[j];
    }
    return total;
}

void Index::train(Row iterations, std::uint64_t seed) {
    const Row lists = postings.size();
    std::mt19937_64 rng(seed);
    std::vector<Row> order(n);
    std::iota(order.begin(),order.end(),0);
    for (Row c=0; c<lists; ++c) {
        std::swap(order[c],order[c+rng()%(n-c)]);
        std::copy_n(at(order[c]),d,centers.data()+c*d);
    }
    std::vector<double> sums(centers.size());
    std::vector<Row> counts(lists);
    std::vector<double> errors(n);
    // Lloyd updates followed by one final assignment to the frozen centroids.
    for (Row round=0;;++round) {
        std::fill(counts.begin(),counts.end(),0);
        std::fill(sums.begin(),sums.end(),0.0);
        for (Row i=0; i<n; ++i) {
            Key best{cost(at(i), center(0)),0};
            for (Row c=1;c<lists;++c)
                best = std::min(best,Key{cost(at(i),center(c)),c});
            auto [loss,c]=best;
            errors[i]=loss;
            assigned[i]=c;
            ++counts[c];
            for(Row j=0;j<d;++j) sums[c*d+j] += at(i)[j];
        }
        if (round==iterations) break;
        for (Row c=0;c<lists;++c) {
            auto dest=centers.data()+c*d;
            if (!counts[c]) {
                auto worst=std::max_element(errors.begin(),errors.end());
                std::copy_n(at(Row(worst-errors.begin())),d,dest);
                *worst=-std::numeric_limits<double>::infinity();
                continue;
            }
            double sq=0;
            for (Row j=0;j<d;++j) sq+=sums[c*d+j]*sums[c*d+j];
            if (cosine && sq==0) continue; // antipodal cancellation: retain prior center
            const double denom=cosine?std::sqrt(sq):double(counts[c]);
            for(Row j=0;j<d;++j) dest[j]=float(sums[c*d+j]/denom);
        }
    }
    for (Row c=0;c<lists;++c) postings[c].reserve(counts[c]);
    for (Row i=0;i<n;++i) postings[assigned[i]].push_back(i);
}

Result Index::search(std::vector<float> query, Row k, Row probes, Row trace_limit) const {
    if (!k || k>n || probes>postings.size() || query.size()!=d)
        throw std::invalid_argument("Invalid query dimension, k or probe count");
    const auto start=Clock::now();
    prepare(query.data(),d,cosine);
    Result result;
    std::priority_queue<Key> heap;
    const auto score=[&](double loss){return l2?loss:-loss;};
    auto consider=[&](Row id){
        const double loss=cost(query.data(), at(id));
        ++result.candidates;
        if (result.visits.size()<trace_limit) result.visits.emplace_back(id,score(loss));
        const Key item{loss,id};
        if (heap.size()==k && heap.top()<=item) return;
        if (heap.size()==k) heap.pop();
        heap.push(item);
    };
    if (!probes) {
        for (Row i=0;i<n;++i) consider(i);
    } else {
        std::vector<Key> route;
        route.reserve(postings.size());
        for (Row c=0;c<postings.size();++c) route.emplace_back(cost(query.data(),center(c)),c);
        std::sort(route.begin(),route.end());
        if (trace_limit)
            for (auto [loss,c]:route) result.routes.emplace_back(c,score(loss));
        for (Row rank=0;rank<probes;++rank)
            for (Row i:postings[route[rank].second]) consider(i);
    }
    while (!heap.empty()) {
        auto [loss,id]=heap.top();
        result.hits.emplace_back(id,score(loss));
        heap.pop();
    }
    std::reverse(result.hits.begin(),result.hits.end());
    result.microseconds=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    return result;
}

Row Index::bytes() const {
    Row result=sizeof(*this)+(stride*n+centers.capacity())*sizeof(float)
               +assigned.capacity()*sizeof(Row)+postings.capacity()*sizeof(std::vector<Row>);
    for(const auto &p:postings) result+=p.capacity()*sizeof(Row);
    return result;
}
std::vector<Row> Index::sizes() const {
    std::vector<Row> result;
    for (const auto &p:postings) result.push_back(p.size());
    return result;
}
}

#include "search.hpp"
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace vr;

int main(){
    std::mt19937 rng(818);
    for (auto metric: {"cosine","ip","l2"}) {
        for (Row d:{1,3,15,16,17,127,513}) {
            std::vector<float> rows(61*d), query(d);
            for (auto &v:rows) v=float(rng()%1000+1)/200;
            for (auto &v:query) v=float(rng()%1000+1)/300;
            Index index(rows,d,metric,8,3,11);
            auto exact = index.search(query,10,0);
            auto all = index.search(query,10,8,61);
            if (exact.hits!=all.hits || all.visits.size()!=61 || all.candidates!=61)
                throw std::logic_error("All lists must be exhaustive");
        }
    }
    try {
        Index invalid({},0,"cosine",0,0,0);
        return 1;
    } catch (const std::invalid_argument&) {}
}

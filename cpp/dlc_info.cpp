// Dump the contents of a .dlc container.
#include <cstdio>
#include <map>
#include <string>

#include "dlc_read.hpp"
#include "dlc_v3norm.hpp"

using namespace dlcflat;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dlc_info <model.dlc> [-n nodes]\n");
        return 2;
    }
    int show_nodes = 0;
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "-n") show_nodes = std::atoi(argv[i + 1]);

    try {
        const Model m = dlc_load_file(argv[1]);
        std::printf("dlc version : %d.%d\n", m.major, m.minor);
        std::printf("converter   : %s %s\n", m.source().c_str(),
                    m.converter_version().c_str());
        for (const Graph& g : m.graphs) {
            std::map<std::string, int> types;
            int with_data = 0, static_count = 0;
            for (const auto& kv : g.tensors) {
                if (kv.second.location == 4) ++static_count;
                if (!kv.second.data.empty()) ++with_data;
            }
            for (const Node& n : g.nodes) ++types[n.type];
            std::printf("graph \"%s\": %zu nodes, %zu tensors (%d static, %d with data)\n",
                        g.name.c_str(), g.nodes.size(), g.tensors.size(),
                        static_count, with_data);
            for (const Tensor* t : g.inputs()) {
                std::printf("  input  %s %s[", t->name.c_str(), t->dtype.c_str());
                for (size_t i = 0; i < t->shape.size(); ++i)
                    std::printf("%s%d", i ? ", " : "", t->shape[i]);
                std::printf("]\n");
            }
            for (const Tensor* t : g.outputs())
                std::printf("  output %s\n", t->name.c_str());
            for (const auto& kv : types)
                std::printf("   %5d  %s\n", kv.second, kv.first.c_str());
            for (int i = 0; i < show_nodes && i < (int)g.nodes.size(); ++i) {
                const Node& n = g.nodes[i];
                std::printf("  %-22s %s\n", n.type.c_str(), n.name.c_str());
                std::printf("     in ");
                for (const std::string& s : n.inputs) std::printf(" %s", s.c_str());
                std::printf("\n     out");
                for (const std::string& s : n.outputs) std::printf(" %s", s.c_str());
                std::printf("\n");
                for (const Attr& a : n.attrs) {
                    std::printf("     .%s = ", a.name.c_str());
                    if (a.kind == "tensor") {
                        std::printf("[");
                        const std::vector<int32_t> v = n.attr_ints(a.name);
                        for (size_t k = 0; k < v.size(); ++k)
                            std::printf("%s%d", k ? ", " : "", v[k]);
                        std::printf("]\n");
                    } else if (a.kind == "string") std::printf("'%s'\n", a.s.c_str());
                    else if (a.kind == "float32") std::printf("%g\n", a.f);
                    else std::printf("%lld\n", (long long)a.i);
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

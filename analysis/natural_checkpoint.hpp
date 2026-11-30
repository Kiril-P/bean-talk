// Morning snapshots for frozen-policy replay (and fresh optimizer at day zero).
#pragma once
#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include "core/hash.hpp"
#include "world/sim.hpp"

namespace bt {
class NaturalCheckpoint {
    template<class Archive, class World>
    static void fields(Archive& transfer, World& sim) {
        auto& s = sim.S_;
        transfer(&sim.day_, 1);
        transfer(&sim.next_birth_, 1);
        transfer(&s.city, 1);
        auto vector = [&](auto& v) { transfer(v.data(), v.size()); };
        vector(s.alive); vector(s.carrying); vector(s.bx); vector(s.by); vector(s.msg);
        vector(s.tx); vector(s.ty); vector(s.fruit); vector(s.emptied);
        vector(s.px); vector(s.py); vector(s.eating); vector(s.patrol_tree);
        vector(s.patrol_left); vector(s.ring_index); vector(s.patrol_k);
        vector(sim.birth_); vector(sim.h_);
        for (int b = 0; b < sim.c_.max_beans; ++b) {
            if (s.alive[b] > 1) throw std::runtime_error("invalid alive flag in checkpoint");
            if (s.alive[b]) transfer(sim.weights_.data() + size_t(b) * sim.shape_.total,
                                      sim.shape_.total);
        }
    }

    static std::array<uint64_t, 7> header(const Sim& s, uint64_t config_hash) {
        return {0x42544e4154555231ULL, s.c_.seed, config_hash, uint64_t(s.c_.max_beans),
                uint64_t(s.c_.tree_count), uint64_t(s.c_.pred_start_count), s.shape_.total};
    }

public:
    static void save(const Sim& s, const std::filesystem::path& path, uint64_t config_hash) {
        const auto tmp = path.string() + ".partial";
        std::ofstream out(tmp, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        uint64_t digest = FNV_OFFSET;
        auto write = [&](const auto* data, size_t count) {
            size_t bytes = count * sizeof(*data);
            if (!bytes) return;
            out.write(reinterpret_cast<const char*>(data), bytes);
            digest = fnv1a(data, bytes, digest);
        };
        const auto h = header(s, config_hash);
        write(h.data(), h.size());
        fields(write, s);
        out.write(reinterpret_cast<const char*>(&digest), sizeof(digest));
        out.close();
        std::filesystem::rename(tmp, path);
    }

    static void load(Sim& s, const std::filesystem::path& path, uint64_t config_hash) {
        std::ifstream in(path, std::ios::binary);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        uint64_t digest = FNV_OFFSET;
        auto read = [&](auto* data, size_t count) {
            size_t bytes = count * sizeof(*data);
            if (!bytes) return;
            in.read(reinterpret_cast<char*>(data), bytes);
            digest = fnv1a(data, bytes, digest);
        };
        auto expected = header(s, config_hash), actual = expected;
        read(actual.data(), actual.size());
        if (actual != expected) throw std::runtime_error("checkpoint configuration mismatch");
        fields(read, s);
        uint64_t stored;
        in.read(reinterpret_cast<char*>(&stored), sizeof(stored));
        if (stored != digest || in.rdbuf()->sgetc() != std::char_traits<char>::eof())
            throw std::runtime_error("checkpoint integrity check failed");
    }
};
} // namespace bt

// Lossless, opt-in capture of the ordinary simulator's own decisions.
#pragma once
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <zlib.h>
#include "world/sim.hpp"

namespace bt {

class TrainingTrace final : public TrainingTraceSink {
    gzFile stream_ = nullptr;
    std::vector<uint8_t> payload_;
    uint64_t days_ = 0, ticks_ = 0, decisions_ = 0;

    template<class T> void scalar(T x) {
        static_assert(std::is_arithmetic<T>::value);
        const auto* p = reinterpret_cast<const uint8_t*>(&x);
        payload_.insert(payload_.end(), p, p + sizeof(T));
    }
    void integer(int x) { scalar(int32_t(x)); }
    void byte(unsigned x) { scalar(uint8_t(x)); }
    template<class T> void array(const T* p, size_t count) {
        if (!count) return;
        const auto* source = reinterpret_cast<const uint8_t*>(p);
        payload_.insert(payload_.end(), source, source + count * sizeof(T));
    }
    void floats(const float* p, size_t count, bool probabilities = false) {
        for (size_t i = 0; i < count; ++i)
            if (!std::isfinite(p[i]) || (probabilities && (p[i] < 0 || p[i] > 1)))
                throw std::runtime_error("invalid neural value in training trajectory");
        array(p, count);
    }
    void reward(double r) {
        if (!std::isfinite(r)) throw std::runtime_error("nonfinite reward in training trajectory");
        scalar(r);
    }
    void write(const void* data, size_t n) {
        if (!stream_ || n > size_t(std::numeric_limits<int>::max()) ||
            (n && gzwrite(stream_, data, unsigned(n)) != int(n)))
            throw std::runtime_error("cannot write trajectory gzip member");
    }
    void frame(char tag) {
        if (payload_.size() > size_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("trajectory frame too large");
        const auto n = uint32_t(payload_.size());
        write(&tag, 1);
        write(&n, 4);
        write(payload_.data(), n);
        payload_.clear();
    }
    void identity(const Sim& s, int bean) { integer(bean); scalar(s.birth_[bean]); }

public:
    TrainingTrace(const std::filesystem::path& path, const Config& c, const std::string& provenance) {
        const uint32_t one = 1;
        static_assert(sizeof(float) == 4 && sizeof(double) == 8 &&
                      std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);
        if (*reinterpret_cast<const uint8_t*>(&one) != 1)
            throw std::runtime_error("trajectory requires a little-endian host");
        if (std::filesystem::exists(path)) throw std::runtime_error("trajectory output already exists: " + path.string());
        stream_ = gzopen(path.c_str(), "wb1x");
        if (!stream_) throw std::runtime_error("cannot open trajectory: " + path.string());
        try {
            if (gzbuffer(stream_, 256 * 1024) != 0) throw std::runtime_error("trajectory gzip buffer failed");
            write("BTTRACE1", 8);
            for (int value : {c.width, c.ticks_per_day, c.max_beans, c.tree_count, c.pred_start_count,
                              c.id_bits, c.message_bits, c.input_size, c.memory_units, c.visible_trees,
                              c.visible_predators, c.heard_beans, c.fruit_per_tree, c.bean_sight,
                              c.talk_range, int(c.type_bit), c.index_bits}) integer(value);
            scalar(c.seed);
            array(provenance.data(), provenance.size());
            frame('H');
        } catch (...) {
            gzclose(stream_);
            stream_ = nullptr;
            throw;
        }
    }
    TrainingTrace(const TrainingTrace&) = delete;
    TrainingTrace& operator=(const TrainingTrace&) = delete;
    ~TrainingTrace() override { if (stream_) gzclose(stream_); }
    // A destructor cannot certify successful capture after an exception. Only explicit
    // close writes the mandatory footer and reports a failed gzip/underlying file close.
    void close() {
        if (!stream_) return;
        scalar(days_); scalar(ticks_); scalar(decisions_);
        frame('E');
        gzFile f = stream_;
        stream_ = nullptr;
        if (gzclose(f) != Z_OK) throw std::runtime_error("cannot finish trajectory gzip member");
    }

    void record_tick(const Sim& s, int t, const std::vector<uint8_t>& picked) override {
        const auto& c = s.c_;
        const auto& a = s.S_;
        const auto& z = s.N_;
        integer(s.day_); integer(t); integer(int(s.alive_.size())); scalar(c.seed);
        for (int x = 0; x < c.tree_count; ++x) {
            integer(a.tx[x]); integer(a.ty[x]); integer(a.fruit[x]); integer(z.fruit[x]);
        }
        for (int q = 0; q < c.pred_start_count; ++q) {
            integer(a.px[q]); integer(a.py[q]); integer(a.eating[q]);
            integer(z.px[q]); integer(z.py[q]); integer(z.eating[q]); integer(s.chase_[q]);
        }
        for (int b : s.alive_) {
            const size_t i = s.entry(b, t);
            const auto& d = s.dec_[b];
            const auto& info = s.info_[b];
            identity(s, b);
            integer(a.bx[b]); integer(a.by[b]); integer(z.bx[b]); integer(z.by[b]);
            byte(a.carrying[b]); byte(z.carrying[b]); byte(!z.alive[b]);
            byte(picked[b]); byte(z.in_city(b) && a.carrying[b]); byte(d.type);
            scalar(d.target_id); integer(d.target_kind); integer(d.target_index);
            // The simulator allocates no interaction reward on the tick a bean is caught.
            reward(z.alive[b] ? s.log_r_[i] : 0.0);
            array(&s.log_sig_[i * c.message_bits], c.message_bits);
            array(z.message(b), c.message_bits);
            array(a.message(b), c.message_bits);
            floats(&s.log_x_[i * c.input_size], c.input_size);
            floats(&s.h_[size_t(b) * c.memory_units], c.memory_units);
            floats(&s.type_p_[size_t(b) * ACTION_TYPES], ACTION_TYPES, true);
            floats(&s.tgt_p_[size_t(b) * c.id_bits], c.id_bits, true);
            floats(&s.sig_p_[size_t(b) * c.message_bits], c.message_bits, true);
            floats(&s.value_[b], 1);
            integer(info.heard_count);
            for (int k = 0; k < info.heard_count; ++k) identity(s, info.heard[k]);
        }
        frame('T');
        ++ticks_;
        decisions_ += s.alive_.size();
    }

    // Evaluation interventions take effect after the natural broadcasts were produced.
    void record_wire(const Sim& s, int t) override {
        integer(s.day_); integer(t); integer(s.alive_count());
        for (int b : s.alive_) {
            if (!s.S_.alive[b]) continue;
            integer(b); array(s.S_.message(b), s.c_.message_bits);
        }
        frame('W');
    }
    void record_dusk(const Sim& s, const DayStats& stats) override {
        integer(s.day_); integer(stats.beans_start); integer(stats.caught); integer(stats.fruit_picked);
        integer(stats.fruit_delivered); integer(stats.fruit_lost_day_end); integer(s.alive_count());
        for (int b = 0; b < s.c_.max_beans; ++b) {
            if (!s.S_.alive[b]) continue;
            identity(s, b);
            // Read the actual final training reward after the outside-carrying adjustment.
            reward(s.log_r_[s.entry(b, s.D_ - 1)]);
        }
        frame('D');
        ++days_;
    }
    void record_night(const Sim& s, const std::vector<int>& ranked, int n_fed) override {
        integer(s.day_); integer(int(ranked.size())); integer(n_fed);
        for (int b : ranked) identity(s, b);
        frame('N');
    }
    void record_birth(const Sim& s, int parent, int child) override {
        integer(s.day_); identity(s, parent); identity(s, child);
        frame('B');
    }
};

} // namespace bt

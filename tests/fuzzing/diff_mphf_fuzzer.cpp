#include "algoat/hash/mphf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using algoat::hash::MPHFConfig;
using algoat::hash::PTHash;
using algoat::hash::RecSplit;

namespace {

template <typename Mphf, typename Key>
void verify_bijection(const Mphf& mphf, const std::vector<Key>& keys) {
    const std::size_t n = keys.size();
    if (mphf.size() != n) {
        __builtin_trap();
    }
    if (n == 0U) {
        return;
    }
    std::vector<std::uint8_t> seen(n, 0U);
    for (const auto& k : keys) {
        const std::size_t idx = mphf(k);
        if (idx >= n || seen[idx] != 0U) {
            __builtin_trap();
        }
        seen[idx] = 1U;
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size < 12U) {
        return 0;
    }

    const std::uint8_t mode = data[0] % 3U;
    std::uint64_t seed = 0ULL;
    std::memcpy(&seed, data + 1U, sizeof(seed));
    const std::uint8_t config_byte = data[9];
    const std::uint8_t leaf_or_offset_byte = data[10];
    const std::uint8_t bucket_or_mask_byte = data[11];

    const std::uint8_t* payload = data + 12U;
    const std::size_t payload_size = size - 12U;

    if (mode == 0U) {
        // Mode 0: Build PTHash & RecSplit on deduplicated fuzzer-generated string keys
        std::vector<std::string> keys;
        std::size_t pos = 0U;
        while (pos < payload_size && keys.size() < 256U) {
            const std::size_t len = static_cast<std::size_t>(payload[pos] & 0x0FU);
            ++pos;
            const std::size_t avail = std::min(len, payload_size - pos);
            keys.emplace_back(reinterpret_cast<const char*>(payload + pos), avail);
            pos += avail;
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

        const double target_bpk = 2.0 + (static_cast<double>(config_byte % 16U) * 0.1);
        const PTHash<std::string> pt(keys.begin(), keys.end(), MPHFConfig{target_bpk, seed});
        verify_bijection(pt, keys);

        const std::size_t leaf_size = 1U + (leaf_or_offset_byte % 8U);
        const std::size_t bucket_size = 1U + (bucket_or_mask_byte % 64U);
        const RecSplit<std::string> rs(keys.begin(), keys.end(), leaf_size, bucket_size, seed);
        verify_bijection(rs, keys);

        const std::string probe = "fuzzer_non_member_probe_xyz";
        if (!keys.empty()) {
            if (pt(probe) >= keys.size() || rs(probe) >= keys.size()) {
                __builtin_trap();
            }
        }

        std::stringstream ss_pt(std::ios::in | std::ios::out | std::ios::binary);
        pt.serialize(ss_pt);
        PTHash<std::string> pt2;
        pt2.deserialize(ss_pt);
        for (const auto& k : keys) {
            if (pt2(k) != pt(k)) {
                __builtin_trap();
            }
        }

        std::stringstream ss_rs(std::ios::in | std::ios::out | std::ios::binary);
        rs.serialize(ss_rs);
        RecSplit<std::string> rs2;
        rs2.deserialize(ss_rs);
        for (const auto& k : keys) {
            if (rs2(k) != rs(k)) {
                __builtin_trap();
            }
        }
        return 0;
    }

    if (mode == 1U) {
        // Mode 1: Hostile arbitrary bytes fed directly to deserialize()
        const std::string raw(reinterpret_cast<const char*>(payload), payload_size);
        {
            std::stringstream ss(raw, std::ios::in | std::ios::binary);
            PTHash<std::uint64_t> pt;
            try {
                pt.deserialize(ss);
                if (pt.size() > 0U && pt(seed) >= pt.size()) {
                    __builtin_trap();
                }
            } catch (const std::runtime_error&) {
            }
        }
        {
            std::stringstream ss(raw, std::ios::in | std::ios::binary);
            RecSplit<std::uint64_t> rs;
            try {
                rs.deserialize(ss);
                if (rs.size() > 0U && rs(seed) >= rs.size()) {
                    __builtin_trap();
                }
            } catch (const std::runtime_error&) {
            }
        }
        return 0;
    }

    // Mode 2: Mutate a valid serialized PTHash & RecSplit stream and verify safe deserialization
    const std::size_t n = 2U + (config_byte % 48U);
    std::vector<std::uint64_t> keys(n);
    for (std::size_t i = 0U; i < n; ++i) {
        keys[i] = seed + i * 0x9E3779B97F4A7C15ULL;
    }

    auto fuzz_mutate_and_load = [&](auto& mphf) {
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        mphf.serialize(ss);
        std::string buf = ss.str();
        if (buf.empty()) {
            return;
        }
        const std::size_t mut_idx = leaf_or_offset_byte % buf.size();
        buf[mut_idx] =
            static_cast<char>(static_cast<std::uint8_t>(buf[mut_idx]) ^ (bucket_or_mask_byte | 1U));
        if ((bucket_or_mask_byte & 1U) != 0U && buf.size() > 4U) {
            buf.resize(buf.size() - (1U + (leaf_or_offset_byte % (buf.size() / 2U))));
        }
        std::stringstream mut_ss(buf, std::ios::in | std::ios::binary);
        std::remove_reference_t<decltype(mphf)> loaded;
        try {
            loaded.deserialize(mut_ss);
            if (loaded.size() > 0U && loaded(keys[0]) >= loaded.size()) {
                __builtin_trap();
            }
        } catch (const std::runtime_error&) {
        }
    };

    const double bpk =
        (bucket_or_mask_byte % 3U == 0U) ? 2.2 : ((bucket_or_mask_byte % 3U == 1U) ? 3.0 : 3.4);
    PTHash<std::uint64_t> pt(keys.begin(), keys.end(), MPHFConfig{bpk, seed});
    fuzz_mutate_and_load(pt);

    RecSplit<std::uint64_t> rs(keys.begin(), keys.end(), 1U + (leaf_or_offset_byte % 8U),
                               8U + (bucket_or_mask_byte % 32U), seed);
    fuzz_mutate_and_load(rs);

    return 0;
}

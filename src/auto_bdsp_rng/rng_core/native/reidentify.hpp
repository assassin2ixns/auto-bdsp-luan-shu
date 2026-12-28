#pragma once
#include "types.hpp"
#include "cancellation.hpp"
#include <optional>
#include <vector>

struct ReidentifyResult {
    u64 seed0;
    u64 seed1;
    u64 advances;
};

// NPC=0 only. The search interval is half-open and refers to the last blink.
// gaps excludes Project_Xs's first (timestamp) interval.
std::optional<u32> reidentify_unique_native(
    u64 seed0, u64 seed1, const std::vector<u8>& kinds, const std::vector<u32>& gaps,
    u32 search_min, u64 search_max, const SearchCancellation* cancellation = nullptr);

std::optional<u32> seed_distance_native(
    u64 seed0, u64 seed1, u64 fresh0, u64 fresh1,
    u32 search_min, u64 search_max, const SearchCancellation* cancellation = nullptr);

std::optional<ReidentifyResult> reidentify_by_intervals_native(
    u64 seed0,
    u64 seed1,
    const std::vector<u32>& raw_intervals,
    int npc,
    u32 search_min,
    u32 search_max, const SearchCancellation* cancellation = nullptr);

std::optional<ReidentifyResult> reidentify_by_intervals_noisy_native(
    u64 seed0,
    u64 seed1,
    const std::vector<u32>& raw_intervals,
    u32 search_min,
    u32 search_max, const SearchCancellation* cancellation = nullptr);

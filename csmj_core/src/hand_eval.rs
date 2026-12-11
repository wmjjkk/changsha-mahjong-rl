//! Exact Changsha Mahjong hand evaluation (Hu / Big Hu stacking) and Shanten calculation.

use crate::tile::{is_258, suit_of, Meld, Tile, TileCounts, NUM_TILE_TYPES};

/// Contextual triggers for timing-based Big Hu patterns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HuContext {
    pub is_self_draw: bool,
    pub is_tian_hu: bool,
    pub is_di_hu: bool,
    pub is_haidi_laoyue: bool,
    pub is_haidi_pao: bool,
    /// Number of winning tiles from a KaiGang flip (0, 1, or 2).
    pub gang_kai_count: u8,
    /// Number of winning tiles from a KaiGang discard (0, 1, or 2).
    pub gang_pao_count: u8,
    pub is_qiang_gang: bool,
}

impl HuContext {
    #[inline]
    pub fn timing_big_hu_count(&self) -> u8 {
        let mut c = 0u8;
        if self.is_tian_hu {
            c += 1;
        }
        if self.is_di_hu {
            c += 1;
        }
        if self.is_haidi_laoyue {
            c += 1;
        }
        if self.is_haidi_pao {
            c += 1;
        }
        c += self.gang_kai_count;
        c += self.gang_pao_count;
        if self.is_qiang_gang {
            c += 1;
        }
        c
    }
}

/// Detailed result of evaluating a 14-tile hand (concealed + melds).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HuResult {
    pub can_hu: bool,
    /// Total stacked Big Hu count (0 means PingHu if can_hu is true).
    pub big_hu_count: u8,
    /// Base payout per loser: 2 for PingHu, 7 * big_hu_count for Big Hu.
    pub base_score: i32,
    pub is_tian_hu: bool,
    pub is_di_hu: bool,

    // Pattern flags (useful for logging, tests, and analysis)
    pub is_ping_hu: bool,
    pub is_peng_peng_hu: bool,
    pub is_jiang_jiang_hu: bool,
    pub is_qing_yi_se: bool,
    pub is_seven_pairs: bool,
    pub seven_pairs_quads: u8,
    pub is_quan_qiu_ren: bool,
}

/// Exact O(9) check whether a single suit's tile counts (sum % 3 == 0) decompose into
/// triplets and sequences. Valid for all counts in 0..=4.
#[inline]
pub fn is_suit_pure_melds(mut s: [u8; 9]) -> bool {
    for i in 0..9 {
        let rem = s[i] % 3;
        if rem != 0 {
            if i >= 7 || s[i + 1] < rem || s[i + 2] < rem {
                return false;
            }
            s[i + 1] -= rem;
            s[i + 2] -= rem;
        }
    }
    true
}

/// Check whether a single suit's tile counts (sum % 3 == 2) decompose into 1 pair + melds.
/// If `require_258` is true, the pair must be at rank index 1, 4, or 7 (numbers 2, 5, 8).
#[inline]
pub fn is_suit_pair_plus_melds(s: &[u8; 9], require_258: bool) -> bool {
    if require_258 {
        for &p in &[1usize, 4, 7] {
            if s[p] >= 2 {
                let mut copy = *s;
                copy[p] -= 2;
                if is_suit_pure_melds(copy) {
                    return true;
                }
            }
        }
        false
    } else {
        for p in 0..9 {
            if s[p] >= 2 {
                let mut copy = *s;
                copy[p] -= 2;
                if is_suit_pure_melds(copy) {
                    return true;
                }
            }
        }
        false
    }
}

/// Check standard 3n+2 structure on concealed hand `counts`.
/// Caller ensures `sum(counts) % 3 == 2`.
pub fn check_standard_3n2(counts: &TileCounts, require_258_pair: bool) -> bool {
    let mut suits = [[0u8; 9]; 3];
    let mut sums = [0u8; 3];
    for t in 0..NUM_TILE_TYPES {
        let c = counts[t];
        if c > 0 {
            let s = t / 9;
            suits[s][t % 9] = c;
            sums[s] += c;
        }
    }

    let mut pair_suit: Option<usize> = None;
    for s in 0..3 {
        match sums[s] % 3 {
            0 => {}
            2 => {
                if pair_suit.is_some() {
                    return false;
                }
                pair_suit = Some(s);
            }
            _ => return false,
        }
    }

    let ps = match pair_suit {
        Some(s) => s,
        None => return false,
    };

    for s in 0..3 {
        if s == ps {
            if !is_suit_pair_plus_melds(&suits[s], require_258_pair) {
                return false;
            }
        } else if sums[s] > 0 && !is_suit_pure_melds(suits[s]) {
            return false;
        }
    }
    true
}

/// Check PengPengHu (all triplets/kongs + 1 pair).
pub fn check_peng_peng_hu(counts: &TileCounts, melds: &[Meld]) -> bool {
    if !melds.iter().all(|m| m.is_triplet_or_gang()) {
        return false;
    }
    let mut pairs = 0u8;
    for &c in counts.iter() {
        match c {
            0 | 3 => {}
            2 => pairs += 1,
            _ => return false,
        }
    }
    pairs == 1
}

/// Check JiangJiangHu (all tiles in concealed hand and melds are 2, 5, or 8; no 3n+2 required).
pub fn check_jiang_jiang_hu(counts: &TileCounts, melds: &[Meld]) -> bool {
    if !melds.iter().all(|m| m.all_258()) {
        return false;
    }
    for (t, &c) in counts.iter().enumerate() {
        if c > 0 && !is_258(t as Tile) {
            return false;
        }
    }
    true
}

/// Check Seven Pairs (no melds, 7 pairs; 4-of-a-kind counts as 2 pairs + 1 quad bonus).
/// Returns `Some(quads)` if valid Seven Pairs, else `None`.
pub fn check_seven_pairs(counts: &TileCounts, melds: &[Meld]) -> Option<u8> {
    if !melds.is_empty() {
        return None;
    }
    let mut pairs = 0u8;
    let mut quads = 0u8;
    for &c in counts.iter() {
        match c {
            0 => {}
            2 => pairs += 1,
            4 => {
                pairs += 2;
                quads += 1;
            }
            _ => return None,
        }
    }
    if pairs == 7 {
        Some(quads)
    } else {
        None
    }
}

/// Check if all tiles across concealed hand and melds belong to a single suit.
pub fn is_all_one_suit(counts: &TileCounts, melds: &[Meld]) -> bool {
    let mut suit: Option<u8> = None;
    for m in melds {
        let ms = m.suit();
        if let Some(s) = suit {
            if s != ms {
                return false;
            }
        } else {
            suit = Some(ms);
        }
    }
    for (t, &c) in counts.iter().enumerate() {
        if c > 0 {
            let ts = suit_of(t as Tile);
            if let Some(s) = suit {
                if s != ts {
                    return false;
                }
            } else {
                suit = Some(ts);
            }
        }
    }
    suit.is_some()
}

/// Check QuanQiuRen (4 open melds, no AnGang, 1 pair remaining in hand).
pub fn check_quan_qiu_ren(counts: &TileCounts, melds: &[Meld]) -> bool {
    if melds.len() != 4 || !melds.iter().all(|m| m.is_open()) {
        return false;
    }
    let mut pairs = 0u8;
    for &c in counts.iter() {
        match c {
            0 => {}
            2 => pairs += 1,
            _ => return false,
        }
    }
    pairs == 1
}

/// Evaluate whether `counts` (already containing the winning tile) + `melds` can Hu under `ctx`.
pub fn evaluate_hu(counts: &TileCounts, melds: &[Meld], ctx: HuContext) -> HuResult {
    let concealed_sum: usize = counts.iter().map(|&c| c as usize).sum();
    if concealed_sum + melds.len() * 3 != 14 {
        return HuResult::default();
    }

    let is_jjh = check_jiang_jiang_hu(counts, melds);
    let seven_pairs_quads = check_seven_pairs(counts, melds);
    let is_7p = seven_pairs_quads.is_some();
    let is_pph = check_peng_peng_hu(counts, melds);
    let is_qqr = check_quan_qiu_ren(counts, melds);

    // Structural validity (3n+2 with any pair, or 7 pairs, or JiangJiangHu)
    let has_3n2_any = is_pph || is_qqr || check_standard_3n2(counts, false);
    let has_valid_structure = has_3n2_any || is_7p || is_jjh;
    if !has_valid_structure {
        return HuResult::default();
    }

    let is_qys = is_all_one_suit(counts, melds);

    let mut big_hu: u8 = 0;
    if is_pph {
        big_hu += 1;
    }
    if is_jjh {
        big_hu += 1;
    }
    if is_qys {
        big_hu += 1;
    }
    if let Some(q) = seven_pairs_quads {
        big_hu += 1 + q;
    }
    if is_qqr {
        big_hu += 1;
    }
    big_hu += ctx.timing_big_hu_count();

    if big_hu > 0 {
        return HuResult {
            can_hu: true,
            big_hu_count: big_hu,
            base_score: 7 * (big_hu as i32),
            is_tian_hu: ctx.is_tian_hu,
            is_di_hu: ctx.is_di_hu,
            is_ping_hu: false,
            is_peng_peng_hu: is_pph,
            is_jiang_jiang_hu: is_jjh,
            is_qing_yi_se: is_qys,
            is_seven_pairs: is_7p,
            seven_pairs_quads: seven_pairs_quads.unwrap_or(0),
            is_quan_qiu_ren: is_qqr,
        };
    }

    // No Big Hu -> must satisfy PingHu (3n+2 with 2/5/8 pair)
    if check_standard_3n2(counts, true) {
        HuResult {
            can_hu: true,
            big_hu_count: 0,
            base_score: 2,
            is_ping_hu: true,
            ..HuResult::default()
        }
    } else {
        HuResult::default()
    }
}

/// Fast check whether a 13-tile hand (`sum + melds*3 == 13`) is Tenpai (waiting on at least 1 tile)
/// under normal rules (no timing big hu).
pub fn is_tenpai_normal(counts13: &TileCounts, melds: &[Meld]) -> bool {
    let mut copy = *counts13;
    for t in 0..NUM_TILE_TYPES {
        if copy[t] < 4 {
            copy[t] += 1;
            if evaluate_hu(&copy, melds, HuContext::default()).can_hu {
                return true;
            }
            copy[t] -= 1;
        }
    }
    false
}

/// Return all waiting tiles (0..27) and their base Hu scores under normal context (no timing big hu).
pub fn waiting_tiles(counts13: &TileCounts, melds: &[Meld]) -> Vec<(Tile, HuResult)> {
    let mut waits = Vec::new();
    let mut copy = *counts13;
    for t in 0..NUM_TILE_TYPES {
        if copy[t] < 4 {
            copy[t] += 1;
            let res = evaluate_hu(&copy, melds, HuContext::default());
            if res.can_hu {
                waits.push((t as Tile, res));
            }
            copy[t] -= 1;
        }
    }
    waits
}

// ============================================================================
// Shanten (向听数) Calculator for Changsha Mahjong
// ============================================================================

/// Compute maximum `(melds, taatsu)` extractable from a single suit `[u8; 9]`,
/// returning all Pareto-optimal `(melds, taatsu)` pairs (small array, at most 5 entries).
fn suit_meld_taatsu_options(suit: &[u8; 9]) -> [i8; 5] {
    // best_taatsu[m] = max taatsu achievable with exactly `m` complete melds (m in 0..=4), -1 if impossible.
    let mut best = [-1i8; 5];
    let mut s = *suit;
    dfs_suit_melds(&mut s, 0, 0, &mut best);
    best
}

fn dfs_suit_melds(s: &mut [u8; 9], idx: usize, m: usize, best: &mut [i8; 5]) {
    let mut i = idx;
    while i < 9 && s[i] == 0 {
        i += 1;
    }
    if i >= 9 {
        // Count max taatsu (pairs, ryanmen/penchan, kanchan) greedily on remaining tiles
        let t = max_taatsu_in_suit(s);
        if t > best[m] {
            best[m] = t;
        }
        return;
    }

    // Branch 1: take triplet at i
    if s[i] >= 3 {
        s[i] -= 3;
        dfs_suit_melds(s, i, m + 1, best);
        s[i] += 3;
    }

    // Branch 2: take sequence (i, i+1, i+2)
    if i <= 6 && s[i] >= 1 && s[i + 1] >= 1 && s[i + 2] >= 1 {
        s[i] -= 1;
        s[i + 1] -= 1;
        s[i + 2] -= 1;
        dfs_suit_melds(s, i, m + 1, best);
        s[i] += 1;
        s[i + 1] += 1;
        s[i + 2] += 1;
    }

    // Branch 3: skip i (leave for taatsu)
    dfs_suit_melds(s, i + 1, m, best);
}

fn max_taatsu_in_suit(orig: &[u8; 9]) -> i8 {
    let mut s = *orig;
    let mut best = 0i8;
    dfs_taatsu(&mut s, 0, 0, &mut best);
    best
}

fn dfs_taatsu(s: &mut [u8; 9], idx: usize, t: i8, best: &mut i8) {
    let mut i = idx;
    while i < 9 && s[i] == 0 {
        i += 1;
    }
    if i >= 9 {
        if t > *best {
            *best = t;
        }
        return;
    }
    // Upper bound pruning
    let rem_tiles: u8 = s[i..].iter().sum();
    if t + (rem_tiles / 2) as i8 <= *best {
        return;
    }

    if s[i] >= 2 {
        s[i] -= 2;
        dfs_taatsu(s, i, t + 1, best);
        s[i] += 2;
    }
    if i <= 7 && s[i] >= 1 && s[i + 1] >= 1 {
        s[i] -= 1;
        s[i + 1] -= 1;
        dfs_taatsu(s, i, t + 1, best);
        s[i] += 1;
        s[i + 1] += 1;
    }
    if i <= 6 && s[i] >= 1 && s[i + 2] >= 1 {
        s[i] -= 1;
        s[i + 2] -= 1;
        dfs_taatsu(s, i, t + 1, best);
        s[i] += 1;
        s[i + 2] += 1;
    }
    dfs_taatsu(s, i + 1, t, best);
}

fn combine_three_suits(o0: &[i8; 5], o1: &[i8; 5], o2: &[i8; 5], need_melds: i32) -> i32 {
    let mut best_value = 0i32; // maximizes 2*m + min(t, need_melds - m)
    for m0 in 0..5 {
        let t0 = o0[m0];
        if t0 < 0 {
            continue;
        }
        for m1 in 0..5 {
            let t1 = o1[m1];
            if t1 < 0 {
                continue;
            }
            for m2 in 0..5 {
                let t2 = o2[m2];
                if t2 < 0 {
                    continue;
                }
                let m = (m0 + m1 + m2) as i32;
                let t = (t0 + t1 + t2) as i32;
                let m_eff = m.min(need_melds);
                let t_eff = t.min(need_melds - m_eff);
                let val = 2 * m_eff + t_eff;
                if val > best_value {
                    best_value = val;
                }
            }
        }
    }
    2 * need_melds - best_value
}

/// Shanten for standard PingHu (3n+2 with 2/5/8 pair).
pub fn shanten_ping_hu(counts: &TileCounts, num_melds: usize) -> i32 {
    let need_melds = 4i32 - num_melds as i32;
    let mut suits = [[0u8; 9]; 3];
    let mut has_single_258 = false;
    for t in 0..NUM_TILE_TYPES {
        let c = counts[t];
        if c > 0 {
            suits[t / 9][t % 9] = c;
            if is_258(t as Tile) {
                has_single_258 = true;
            }
        }
    }

    let base_opts = [
        suit_meld_taatsu_options(&suits[0]),
        suit_meld_taatsu_options(&suits[1]),
        suit_meld_taatsu_options(&suits[2]),
    ];

    // Case 1: no 258 pair extracted yet
    let mut best = combine_three_suits(&base_opts[0], &base_opts[1], &base_opts[2], need_melds);
    if !has_single_258 {
        best += 1; // need an extra draw to acquire at least one 2/5/8 tile
    }

    // Case 2: try extracting each available 2/5/8 pair
    for s in 0..3 {
        for &p in &[1usize, 4, 7] {
            if suits[s][p] >= 2 {
                let mut modified = suits[s];
                modified[p] -= 2;
                let mod_opt = suit_meld_taatsu_options(&modified);
                let val = match s {
                    0 => combine_three_suits(&mod_opt, &base_opts[1], &base_opts[2], need_melds),
                    1 => combine_three_suits(&base_opts[0], &mod_opt, &base_opts[2], need_melds),
                    _ => combine_three_suits(&base_opts[0], &base_opts[1], &mod_opt, need_melds),
                } - 1;
                if val < best {
                    best = val;
                }
            }
        }
    }

    best
}

/// Shanten for Seven Pairs (valid only with 0 melds; 4-of-a-kind counts as 2 pairs in Changsha).
pub fn shanten_seven_pairs(counts: &TileCounts, num_melds: usize) -> i32 {
    if num_melds > 0 {
        return 99;
    }
    let pairs: i32 = counts.iter().map(|&c| (c / 2) as i32).sum();
    6 - pairs
}

/// Shanten for JiangJiangHu (all 14 tiles are 2, 5, 8; no 3n+2 needed).
pub fn shanten_jiang_jiang_hu(counts: &TileCounts, melds: &[Meld]) -> i32 {
    if !melds.iter().all(|m| m.all_258()) {
        return 99;
    }
    let mut count_258 = (melds.len() * 3) as i32;
    for (t, &c) in counts.iter().enumerate() {
        if is_258(t as Tile) {
            count_258 += c as i32;
        }
    }
    (13 - count_258).max(-1)
}

/// Shanten for PengPengHu (all triplets + any pair).
pub fn shanten_peng_peng_hu(counts: &TileCounts, melds: &[Meld]) -> i32 {
    if !melds.iter().all(|m| m.is_triplet_or_gang()) {
        return 99;
    }
    let need = 4i32 - melds.len() as i32;
    let mut triplets = 0i32;
    let mut pairs = 0i32;
    for &c in counts.iter() {
        if c >= 3 {
            triplets += 1;
        } else if c == 2 {
            pairs += 1;
        }
    }
    let m = triplets.min(need);
    let rem = need - m;
    if pairs > 0 {
        2 * rem - (pairs - 1).min(rem) - 1
    } else {
        2 * rem
    }
}

/// Shanten for QingYiSe (single suit 3n+2 with any pair, or single suit 7 pairs).
pub fn shanten_qing_yi_se(counts: &TileCounts, melds: &[Meld]) -> i32 {
    let mut forced_suit: Option<usize> = None;
    for m in melds {
        let s = m.suit() as usize;
        if let Some(fs) = forced_suit {
            if fs != s {
                return 99;
            }
        } else {
            forced_suit = Some(s);
        }
    }

    let need_melds = 4i32 - melds.len() as i32;
    let empty_opt = [0i8, -1, -1, -1, -1];
    let mut best = 99i32;

    let suits_to_try: &[usize] = match forced_suit {
        Some(0) => &[0],
        Some(1) => &[1],
        Some(2) => &[2],
        _ => &[0, 1, 2],
    };

    for &s in suits_to_try {
        let mut suit = [0u8; 9];
        let mut total_in_suit = 0u8;
        for r in 0..9 {
            suit[r] = counts[s * 9 + r];
            total_in_suit += suit[r];
        }
        let opt = suit_meld_taatsu_options(&suit);
        let mut sh = combine_three_suits(&opt, &empty_opt, &empty_opt, need_melds);
        if total_in_suit == 0 {
            sh += 1;
        }
        for p in 0..9 {
            if suit[p] >= 2 {
                let mut mod_s = suit;
                mod_s[p] -= 2;
                let mod_opt = suit_meld_taatsu_options(&mod_s);
                let v = combine_three_suits(&mod_opt, &empty_opt, &empty_opt, need_melds) - 1;
                if v < sh {
                    sh = v;
                }
            }
        }
        // Also single-suit 7 pairs if 0 melds
        if melds.is_empty() {
            let pairs: i32 = suit.iter().map(|&c| (c / 2) as i32).sum();
            let singles: i32 = suit.iter().map(|&c| (c % 2) as i32).sum();
            let missing_tiles = (14 - total_in_suit as i32).max(0);
            // Pairs already formed + each single needs 1 draw + each pair from scratch needs 2 draws
            let need_pairs = (7 - pairs).max(0);
            let from_singles = singles.min(need_pairs);
            let from_scratch = need_pairs - from_singles;
            let sh7 = (from_singles + 2 * from_scratch - 1).max(missing_tiles - 1);
            if sh7 < sh {
                sh = sh7;
            }
        }
        if sh < best {
            best = sh;
        }
    }
    best
}

/// Overall Changsha Mahjong Shanten: minimum across all valid winning routes.
#[derive(Clone, Copy, Debug)]
pub struct ShantenBreakdown {
    pub overall: i32,
    pub ping_hu: i32,
    pub seven_pairs: i32,
    pub jiang_jiang_hu: i32,
    pub peng_peng_hu: i32,
    pub qing_yi_se: i32,
}

pub fn shanten_all(counts: &TileCounts, melds: &[Meld]) -> ShantenBreakdown {
    let ping_hu = shanten_ping_hu(counts, melds.len());
    let seven_pairs = shanten_seven_pairs(counts, melds.len());
    let jiang_jiang_hu = shanten_jiang_jiang_hu(counts, melds);
    let peng_peng_hu = shanten_peng_peng_hu(counts, melds);
    let qing_yi_se = shanten_qing_yi_se(counts, melds);
    let overall = ping_hu
        .min(seven_pairs)
        .min(jiang_jiang_hu)
        .min(peng_peng_hu)
        .min(qing_yi_se);
    ShantenBreakdown {
        overall,
        ping_hu,
        seven_pairs,
        jiang_jiang_hu,
        peng_peng_hu,
        qing_yi_se,
    }
}

// ============================================================================
// Changsha Starting-Hand Hu (起手胡): 大四喜 / 板板胡 / 缺一色 / 六六顺
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QishouHuInfo {
    /// Matched pattern names (e.g., ["大四喜", "缺一色"]).
    pub patterns: Vec<&'static str>,
    /// Total stacked starting-hand Hu count (each counts as 1 PingHu = 2 pts per loser).
    pub count: u8,
    /// Proof tiles revealed to the table (quads/triplets, or full hand for 板板胡/缺一色).
    pub revealed_tiles: Vec<Tile>,
}

/// Evaluate Changsha Mahjong starting-hand Hu patterns on a freshly dealt hand (13 or 14 tiles).
pub fn evaluate_qishou_hu(counts: &TileCounts) -> QishouHuInfo {
    let mut patterns: Vec<&'static str> = Vec::new();
    let mut reveal_full = false;
    let mut partial_reveal: Vec<Tile> = Vec::new();

    // 1. 大四喜: 4 identical tiles (each quad counts +1)
    // 4. 六六顺: 2 groups of triplets (count == 3; every 2 triplets counts +1)
    let mut triplets: Vec<Tile> = Vec::new();
    for t in 0..NUM_TILE_TYPES {
        let c = counts[t];
        if c == 4 {
            patterns.push("大四喜");
            for _ in 0..4 {
                partial_reveal.push(t as Tile);
            }
        } else if c == 3 {
            triplets.push(t as Tile);
        }
    }
    let liuliu_pairs = triplets.len() / 2;
    for k in 0..liuliu_pairs {
        patterns.push("六六顺");
        for &tt in &triplets[k * 2..k * 2 + 2] {
            for _ in 0..3 {
                partial_reveal.push(tt);
            }
        }
    }

    // 2. 板板胡: completely missing 2, 5, 8 across all suits
    let has_any_258 = (0..NUM_TILE_TYPES).any(|t| counts[t] > 0 && is_258(t as Tile));
    if !has_any_258 {
        patterns.push("板板胡");
        reveal_full = true;
    }

    // 3. 缺一色: missing at least one suit among 万/筒/条
    let mut suit_sums = [0u8; 3];
    for t in 0..NUM_TILE_TYPES {
        suit_sums[t / 9] += counts[t];
    }
    if suit_sums.iter().any(|&s_sum| s_sum == 0) {
        patterns.push("缺一色");
        reveal_full = true;
    }

    let count = patterns.len() as u8;
    let revealed_tiles = if count == 0 {
        Vec::new()
    } else if reveal_full {
        let mut all = Vec::with_capacity(14);
        for t in 0..NUM_TILE_TYPES {
            for _ in 0..counts[t] {
                all.push(t as Tile);
            }
        }
        all
    } else {
        partial_reveal
    };

    QishouHuInfo {
        patterns,
        count,
        revealed_tiles,
    }
}

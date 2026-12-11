//! Zero-copy C-ABI FFI exports for `csmj_core` (consumed by `python/csmj_core.py` via ctypes).
//! Requires zero external crates and zero per-step heap allocations on the Python boundary.

use std::fmt::Write as _;
use std::slice;

use crate::bot::choose_heuristic_action;
use crate::hand_eval::HuResult;
use crate::obs::{encode_actor_obs, encode_oracle_extra, ACTOR_OBS_SIZE, ORACLE_OBS_SIZE};
use crate::state::{GameState, Phase};
use crate::tile::{MeldKind, NUM_ACTIONS, NUM_PLAYERS, NUM_TILE_TYPES};
use crate::vec_env::VecEnv;

#[no_mangle]
pub extern "C" fn csmj_vec_new(num_envs: usize, base_seed: u64, num_threads: usize) -> *mut VecEnv {
    Box::into_raw(Box::new(VecEnv::new(num_envs, base_seed, num_threads)))
}

#[no_mangle]
pub unsafe extern "C" fn csmj_vec_free(ptr: *mut VecEnv) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn csmj_vec_observe(
    ptr: *const VecEnv,
    actor_out: *mut f32,
    oracle_out: *mut f32,
    mask_out: *mut u8,
    players_out: *mut u8,
) {
    let venv = &*ptr;
    let n = venv.num_envs();
    let actor_buf = slice::from_raw_parts_mut(actor_out, n * ACTOR_OBS_SIZE);
    let oracle_buf = slice::from_raw_parts_mut(oracle_out, n * ORACLE_OBS_SIZE);
    let mask_buf = slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS);
    let player_buf = slice::from_raw_parts_mut(players_out, n);

    let chunk = (n + venv.num_threads - 1) / venv.num_threads;
    std::thread::scope(|s| {
        let mut ec = venv.envs.chunks(chunk);
        let mut ac = actor_buf.chunks_mut(chunk * ACTOR_OBS_SIZE);
        let mut oc = oracle_buf.chunks_mut(chunk * ORACLE_OBS_SIZE);
        let mut mc = mask_buf.chunks_mut(chunk * NUM_ACTIONS);
        let mut pc = player_buf.chunks_mut(chunk);

        while let (Some(e), Some(a), Some(o), Some(m), Some(p)) =
            (ec.next(), ac.next(), oc.next(), mc.next(), pc.next())
        {
            s.spawn(move || {
                for i in 0..e.len() {
                    let env = &e[i];
                    let seat = env.current_player().unwrap_or(0);
                    p[i] = seat as u8;
                    let a_slice = &mut a[i * ACTOR_OBS_SIZE..(i + 1) * ACTOR_OBS_SIZE];
                    encode_actor_obs(env, seat, a_slice);
                    let o_slice = &mut o[i * ORACLE_OBS_SIZE..(i + 1) * ORACLE_OBS_SIZE];
                    o_slice[..ACTOR_OBS_SIZE].copy_from_slice(a_slice);
                    encode_oracle_extra(env, seat, &mut o_slice[ACTOR_OBS_SIZE..ORACLE_OBS_SIZE]);
                    let mask = env.legal_actions_mask();
                    let dst = &mut m[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
                    for k in 0..NUM_ACTIONS {
                        dst[k] = mask[k] as u8;
                    }
                }
            });
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn csmj_vec_step(
    ptr: *mut VecEnv,
    actions_in: *const i64,
    actor_out: *mut f32,
    oracle_out: *mut f32,
    mask_out: *mut u8,
    players_out: *mut u8,
    dones_out: *mut u8,
    base_rew_out: *mut f32,
    eval_rew_out: *mut f32,
) {
    let venv = &mut *ptr;
    let n = venv.num_envs();
    let actions = slice::from_raw_parts(actions_in, n);
    let actor_buf = slice::from_raw_parts_mut(actor_out, n * ACTOR_OBS_SIZE);
    let oracle_buf = slice::from_raw_parts_mut(oracle_out, n * ORACLE_OBS_SIZE);
    let mask_buf = slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS);
    let player_buf = slice::from_raw_parts_mut(players_out, n);
    let done_buf = slice::from_raw_parts_mut(dones_out, n);
    let base_buf = slice::from_raw_parts_mut(base_rew_out, n * NUM_PLAYERS);
    let eval_buf = slice::from_raw_parts_mut(eval_rew_out, n * NUM_PLAYERS);

    let (reset_seeds, reset_dealers) = venv.alloc_reset_seeds(n);
    let threads = venv.num_threads;
    let chunk = (n + threads - 1) / threads;

    std::thread::scope(|s| {
        let mut ec = venv.envs.chunks_mut(chunk);
        let mut actc = actions.chunks(chunk);
        let mut sc = reset_seeds.chunks(chunk);
        let mut dlc = reset_dealers.chunks(chunk);
        let mut ac = actor_buf.chunks_mut(chunk * ACTOR_OBS_SIZE);
        let mut oc = oracle_buf.chunks_mut(chunk * ORACLE_OBS_SIZE);
        let mut mc = mask_buf.chunks_mut(chunk * NUM_ACTIONS);
        let mut pc = player_buf.chunks_mut(chunk);
        let mut dc = done_buf.chunks_mut(chunk);
        let mut brc = base_buf.chunks_mut(chunk * NUM_PLAYERS);
        let mut erc = eval_buf.chunks_mut(chunk * NUM_PLAYERS);

        while let (
            Some(e),
            Some(act),
            Some(seed_s),
            Some(dl_s),
            Some(a),
            Some(o),
            Some(m),
            Some(p),
            Some(d),
            Some(br),
            Some(er),
        ) = (
            ec.next(),
            actc.next(),
            sc.next(),
            dlc.next(),
            ac.next(),
            oc.next(),
            mc.next(),
            pc.next(),
            dc.next(),
            brc.next(),
            erc.next(),
        ) {
            s.spawn(move || {
                for i in 0..e.len() {
                    e[i].step(act[i] as usize);
                    if e[i].is_terminal() {
                        d[i] = 1;
                        for seat in 0..NUM_PLAYERS {
                            br[i * NUM_PLAYERS + seat] = e[i].outcome.base_rewards[seat] as f32;
                            er[i * NUM_PLAYERS + seat] = e[i].outcome.eval_rewards[seat] as f32;
                        }
                        e[i] = GameState::new(seed_s[i], dl_s[i]);
                    } else {
                        d[i] = 0;
                        for seat in 0..NUM_PLAYERS {
                            br[i * NUM_PLAYERS + seat] = 0.0;
                            er[i * NUM_PLAYERS + seat] = 0.0;
                        }
                    }

                    let seat = e[i].current_player().unwrap_or(0);
                    p[i] = seat as u8;
                    let a_slice = &mut a[i * ACTOR_OBS_SIZE..(i + 1) * ACTOR_OBS_SIZE];
                    encode_actor_obs(&e[i], seat, a_slice);
                    let o_slice = &mut o[i * ORACLE_OBS_SIZE..(i + 1) * ORACLE_OBS_SIZE];
                    o_slice[..ACTOR_OBS_SIZE].copy_from_slice(a_slice);
                    encode_oracle_extra(&e[i], seat, &mut o_slice[ACTOR_OBS_SIZE..ORACLE_OBS_SIZE]);
                    let mask = e[i].legal_actions_mask();
                    let dst = &mut m[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
                    for k in 0..NUM_ACTIONS {
                        dst[k] = mask[k] as u8;
                    }
                }
            });
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn csmj_vec_heuristic_actions(ptr: *const VecEnv, actions_out: *mut i64) {
    let venv = &*ptr;
    let n = venv.num_envs();
    let out = slice::from_raw_parts_mut(actions_out, n);
    let chunk = (n + venv.num_threads - 1) / venv.num_threads;

    std::thread::scope(|s| {
        for (ec, oc) in venv.envs.chunks(chunk).zip(out.chunks_mut(chunk)) {
            s.spawn(move || {
                for (env, dst) in ec.iter().zip(oc.iter_mut()) {
                    *dst = choose_heuristic_action(env) as i64;
                }
            });
        }
    });
}

// ============================================================================
// Single-Game Interactive FFI (for Human-vs-AI Web Table & Replay Analysis)
// ============================================================================

#[no_mangle]
pub extern "C" fn csmj_game_new(seed: u64, dealer: usize) -> *mut GameState {
    Box::into_raw(Box::new(GameState::new(seed, dealer)))
}

#[no_mangle]
pub unsafe extern "C" fn csmj_game_free(ptr: *mut GameState) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

/// Execute `action_id` if legal. Returns 1 on success, 0 if illegal or terminal.
#[no_mangle]
pub unsafe extern "C" fn csmj_game_step(ptr: *mut GameState, action_id: usize) -> i32 {
    let gs = &mut *ptr;
    if gs.is_terminal() || action_id >= NUM_ACTIONS {
        return 0;
    }
    let mask = gs.legal_actions_mask();
    if !mask[action_id] {
        return 0;
    }
    gs.step(action_id);
    1
}

/// Encode Actor + Oracle obs and legal mask for `viewer` (pass -1 to use current_player).
#[no_mangle]
pub unsafe extern "C" fn csmj_game_observe(
    ptr: *const GameState,
    viewer: i32,
    actor_out: *mut f32,
    oracle_out: *mut f32,
    mask_out: *mut u8,
) -> i32 {
    let gs = &*ptr;
    let seat = if viewer >= 0 && (viewer as usize) < NUM_PLAYERS {
        viewer as usize
    } else {
        match gs.current_player() {
            Some(p) => p,
            None => return -1,
        }
    };
    let a_buf = slice::from_raw_parts_mut(actor_out, ACTOR_OBS_SIZE);
    let o_buf = slice::from_raw_parts_mut(oracle_out, ORACLE_OBS_SIZE);
    let m_buf = slice::from_raw_parts_mut(mask_out, NUM_ACTIONS);

    encode_actor_obs(gs, seat, a_buf);
    o_buf[..ACTOR_OBS_SIZE].copy_from_slice(a_buf);
    encode_oracle_extra(gs, seat, &mut o_buf[ACTOR_OBS_SIZE..ORACLE_OBS_SIZE]);

    let mask = gs.legal_actions_mask();
    let is_turn = gs.current_player() == Some(seat);
    for k in 0..NUM_ACTIONS {
        m_buf[k] = if is_turn && mask[k] { 1 } else { 0 };
    }
    seat as i32
}

#[no_mangle]
pub unsafe extern "C" fn csmj_game_heuristic_action(ptr: *const GameState) -> i64 {
    let gs = &*ptr;
    if gs.is_terminal() {
        return -1;
    }
    choose_heuristic_action(gs) as i64
}

fn format_hu_tags(hr: &HuResult) -> Vec<&'static str> {
    let mut tags = Vec::new();
    if hr.is_tian_hu {
        tags.push("天胡");
    }
    if hr.is_di_hu {
        tags.push("地胡");
    }
    if hr.is_ping_hu {
        tags.push("平胡");
    }
    if hr.is_peng_peng_hu {
        tags.push("碰碰胡");
    }
    if hr.is_jiang_jiang_hu {
        tags.push("将将胡");
    }
    if hr.is_qing_yi_se {
        tags.push("清一色");
    }
    if hr.is_seven_pairs {
        match hr.seven_pairs_quads {
            0 => tags.push("七小对"),
            1 => tags.push("豪华七小对"),
            2 => tags.push("双豪华七小对"),
            _ => tags.push("三豪华七小对"),
        }
    }
    if hr.is_quan_qiu_ren {
        tags.push("全求人");
    }
    if hr.big_hu_count > 0 && tags.is_empty() {
        tags.push("时机大胡");
    }
    tags
}

fn serialize_state_json(gs: &GameState, viewer: i32, reveal_all: bool) -> String {
    let mut s = String::with_capacity(4096);
    let show_all = reveal_all || gs.is_terminal();

    let (phase_name, target_tiles): (&str, Vec<u8>) = match &gs.phase {
        Phase::PlayTurn { .. } => ("play_turn", gs.just_drew.into_iter().collect()),
        Phase::RespondKaiGangSelf { flipped, .. } => ("respond_kai_gang_self", flipped.to_vec()),
        Phase::RespondDiscard { tile, .. } => ("respond_discard", vec![*tile]),
        Phase::RespondQiangGang { tile, .. } => ("respond_qiang_gang", vec![*tile]),
        Phase::RespondGangPao { flipped, .. } => ("respond_gang_pao", flipped.to_vec()),
        Phase::AskSea { .. } => ("ask_sea", vec![]),
        Phase::Terminal => ("terminal", vec![]),
    };

    let cur_p: i32 = gs.current_player().map(|p| p as i32).unwrap_or(-1);
    let _ = write!(
        s,
        "{{\"dealer\":{},\"current_player\":{},\"phase\":\"{}\",\"wall_rem\":{},\"turn_count\":{},\"is_terminal\":{},\"is_sea_draw\":{},\"target_tiles\":{:?},",
        gs.dealer,
        cur_p,
        phase_name,
        gs.wall_rem(),
        gs.turn_count,
        gs.is_terminal(),
        gs.is_sea_draw,
        target_tiles,
    );

    // just_drew
    match gs.just_drew {
        Some(t) if show_all || cur_p == viewer => {
            let _ = write!(s, "\"just_drew\":{},", t);
        }
        _ => {
            s.push_str("\"just_drew\":null,");
        }
    }

    // gang_locked & pass_hu_locked (only show own pass_hu_locked unless show_all)
    let _ = write!(s, "\"gang_locked\":{:?},", gs.gang_locked);
    let mut vis_pass = [false; NUM_PLAYERS];
    for p in 0..NUM_PLAYERS {
        if show_all || p as i32 == viewer {
            vis_pass[p] = gs.pass_hu_locked[p];
        }
    }
    let _ = write!(s, "\"pass_hu_locked\":{:?},", vis_pass);

    // hand_sizes & hands (list of tile IDs sorted; null for hidden opponent hands)
    let hand_sizes: Vec<usize> = (0..NUM_PLAYERS)
        .map(|p| gs.hands[p].iter().map(|&c| c as usize).sum())
        .collect();
    let _ = write!(s, "\"hand_sizes\":{:?},\"hands\":[", hand_sizes);
    for p in 0..NUM_PLAYERS {
        if p > 0 {
            s.push(',');
        }
        if show_all || p as i32 == viewer {
            let mut tiles = Vec::with_capacity(14);
            for t in 0..NUM_TILE_TYPES {
                for _ in 0..gs.hands[p][t] {
                    tiles.push(t as u8);
                }
            }
            let _ = write!(s, "{:?}", tiles);
        } else {
            s.push_str("null");
        }
    }
    s.push_str("],");

    // melds
    s.push_str("\"melds\":[");
    for p in 0..NUM_PLAYERS {
        if p > 0 {
            s.push(',');
        }
        s.push('[');
        for (mi, m) in gs.melds[p].iter().enumerate() {
            if mi > 0 {
                s.push(',');
            }
            let kind_str = match m.kind {
                MeldKind::Chi => "chi",
                MeldKind::Pon => "pon",
                MeldKind::MingGang => "ming_gang",
                MeldKind::AnGang => "an_gang",
                MeldKind::JiaGang => "jia_gang",
            };
            let hidden_an = m.kind == MeldKind::AnGang && !show_all && p as i32 != viewer;
            let (ts, len) = m.tiles();
            if hidden_an {
                let _ = write!(
                    s,
                    "{{\"kind\":\"{}\",\"tiles\":[-1,-1,-1,-1],\"from_seat\":{},\"is_kai_gang\":{}}}",
                    kind_str, m.from_seat, m.is_kai_gang
                );
            } else {
                let _ = write!(
                    s,
                    "{{\"kind\":\"{}\",\"tiles\":{:?},\"from_seat\":{},\"is_kai_gang\":{}}}",
                    kind_str,
                    &ts[..len],
                    m.from_seat,
                    m.is_kai_gang
                );
            }
        }
        s.push(']');
    }
    s.push_str("],");

    // discards
    s.push_str("\"discards\":[");
    for p in 0..NUM_PLAYERS {
        if p > 0 {
            s.push(',');
        }
        let _ = write!(s, "{:?}", gs.discards[p]);
    }
    s.push_str("],");

    // legal_actions for viewer (only non-empty when viewer == current_player)
    let mut legal_ids = Vec::new();
    if !gs.is_terminal() && cur_p == viewer {
        let mask = gs.legal_actions_mask();
        for (id, &ok) in mask.iter().enumerate() {
            if ok {
                legal_ids.push(id);
            }
        }
    }
    let _ = write!(s, "\"legal_actions\":{:?},", legal_ids);

    // Starting-hand Hu (起手胡) info & zero-sum rewards
    s.push_str("\"qishou_hus\":[");
    for p in 0..NUM_PLAYERS {
        if p > 0 {
            s.push(',');
        }
        let q = &gs.qishou_hus[p];
        let _ = write!(
            s,
            "{{\"count\":{},\"patterns\":{:?},\"revealed_tiles\":{:?}}}",
            q.count, q.patterns, q.revealed_tiles
        );
    }
    let _ = write!(s, "],\"qishou_rewards\":{:?},", gs.qishou_rewards);

    // Most recent KaiGang flip record (2 flipped tiles)
    match gs.last_kai_gang {
        Some(kg) => {
            let _ = write!(
                s,
                "\"last_kai_gang\":{{\"seat\":{},\"gang_tile\":{},\"flipped\":{:?},\"can_hu_self\":{:?},\"seq\":{}}},",
                kg.seat, kg.gang_tile, kg.flipped, kg.can_hu_self, kg.seq
            );
        }
        None => {
            s.push_str("\"last_kai_gang\":null,");
        }
    }

    // outcome (if terminal)
    if gs.is_terminal() {
        let o = &gs.outcome;
        let loser_str = match o.loser {
            Some(l) => l.to_string(),
            None => "null".to_string(),
        };
        let _ = write!(
            s,
            "\"outcome\":{{\"is_draw\":{},\"is_self_draw\":{},\"winners\":{:?},\"loser\":{},\"base_rewards\":{:?},\"eval_rewards\":{:?},\"bird_seats\":{:?},\"bird_values\":{:?},\"hu_details\":[",
            o.is_draw,
            o.is_self_draw,
            o.winners,
            loser_str,
            o.base_rewards,
            o.eval_rewards,
            o.bird_seats,
            o.bird_values
        );
        for p in 0..NUM_PLAYERS {
            if p > 0 {
                s.push(',');
            }
            if let Some(hr) = o.hu_results[p] {
                let tags = format_hu_tags(&hr);
                let _ = write!(
                    s,
                    "{{\"big_hu_count\":{},\"base_score\":{},\"tags\":{:?}}}",
                    hr.big_hu_count, hr.base_score, tags
                );
            } else {
                s.push_str("null");
            }
        }
        s.push_str("]}}");
    } else {
        s.push_str("\"outcome\":null}");
    }
    s
}

/// Write JSON state string into `out_buf`. Returns required byte length (truncated safely if cap too small).
#[no_mangle]
pub unsafe extern "C" fn csmj_game_state_json(
    ptr: *const GameState,
    viewer: i32,
    reveal_all: u8,
    out_buf: *mut u8,
    buf_cap: usize,
) -> usize {
    let gs = &*ptr;
    let json = serialize_state_json(gs, viewer, reveal_all != 0);
    let bytes = json.as_bytes();
    let n = bytes.len().min(buf_cap);
    if n > 0 && !out_buf.is_null() {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, n);
    }
    bytes.len()
}

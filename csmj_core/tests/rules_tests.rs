use std::time::Instant;

use csmj_core::bot::{choose_heuristic_action, choose_random_action};
use csmj_core::hand_eval::{evaluate_hu, evaluate_qishou_hu, shanten_all, HuContext};
use csmj_core::rng::FastRng;
use csmj_core::state::{GameState, Phase};
use csmj_core::tile::{
    parse_hand, parse_tile, Action, Meld, MeldKind, Tile, NUM_PLAYERS, NUM_TILE_TYPES, TOTAL_TILES,
};
use csmj_core::vec_env::VecEnv;

fn t(s: &str) -> Tile {
    parse_tile(s).unwrap()
}

/// Helper to build a valid 108-tile deck given 4 exact starting hands (13 each + dealer 14th)
/// and an explicit front/tail sequence for the wall; remaining tiles fill the middle.
fn build_deck_with(
    hands: [&str; 4],
    dealer_14th: &str,
    wall_front: &[&str],
    wall_back: &[&str], // wall_back.last() is popped FIRST by draw_from_tail()
) -> Vec<Tile> {
    let mut rem = [4u8; NUM_TILE_TYPES];
    let mut deck = Vec::with_capacity(TOTAL_TILES);

    for h in &hands {
        let counts = parse_hand(h);
        let mut n = 0;
        for (tile, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                assert!(rem[tile] > 0, "Tile {} overused", tile);
                rem[tile] -= 1;
                deck.push(tile as Tile);
                n += 1;
            }
        }
        assert_eq!(n, 13, "Hand '{}' must have 13 tiles", h);
    }

    let d14 = t(dealer_14th);
    assert!(rem[d14 as usize] > 0, "dealer_14th {} overused", dealer_14th);
    rem[d14 as usize] -= 1;
    deck.push(d14);

    let mut front = Vec::new();
    for s in wall_front {
        let tile = t(s);
        assert!(rem[tile as usize] > 0, "wall_front {} overused", s);
        rem[tile as usize] -= 1;
        front.push(tile);
    }

    let mut back = Vec::new();
    for s in wall_back {
        let tile = t(s);
        assert!(rem[tile as usize] > 0, "wall_back {} overused", s);
        rem[tile as usize] -= 1;
        back.push(tile);
    }

    let mut mid = Vec::new();
    for tile in 0..NUM_TILE_TYPES {
        for _ in 0..rem[tile] {
            mid.push(tile as Tile);
        }
    }

    deck.extend(front);
    deck.extend(mid);
    deck.extend(back);
    assert_eq!(deck.len(), TOTAL_TILES);
    deck
}

#[test]
fn test_ping_hu_requires_258_pair() {
    let h_ok = parse_hand("123456m 789p 12355s");
    let res_ok = evaluate_hu(&h_ok, &[], HuContext::default());
    assert!(res_ok.can_hu);
    assert!(res_ok.is_ping_hu);
    assert_eq!(res_ok.big_hu_count, 0);
    assert_eq!(res_ok.base_score, 2);

    let h_bad = parse_hand("123456m 789p 11123s");
    let res_bad = evaluate_hu(&h_bad, &[], HuContext::default());
    assert!(!res_bad.can_hu);

    // Same non-258 hand WITH timing Big Hu (HaidiLaoYue) -> CAN Hu as Big Hu (7)!
    let res_haidi = evaluate_hu(
        &h_bad,
        &[],
        HuContext {
            is_self_draw: true,
            is_haidi_laoyue: true,
            ..HuContext::default()
        },
    );
    assert!(res_haidi.can_hu);
    assert_eq!(res_haidi.big_hu_count, 1);
    assert_eq!(res_haidi.base_score, 7);
}

#[test]
fn test_big_hu_patterns_and_stacking() {
    // 1. JiangJiangHu WITHOUT 3n+2 structure!
    let jjh = parse_hand("258m 2258p 2558888s");
    let r_jjh = evaluate_hu(&jjh, &[], HuContext::default());
    assert!(r_jjh.can_hu);
    assert!(r_jjh.is_jiang_jiang_hu);
    assert!(!r_jjh.is_peng_peng_hu);
    assert_eq!(r_jjh.big_hu_count, 1);
    assert_eq!(r_jjh.base_score, 7);

    // 2. JiangJiangHu + PengPengHu stacking (= 2 big hus = 14)
    let jjh_pph = parse_hand("222555m 888p 22255s");
    let r = evaluate_hu(&jjh_pph, &[], HuContext::default());
    assert!(r.can_hu);
    assert!(r.is_jiang_jiang_hu && r.is_peng_peng_hu);
    assert_eq!(r.big_hu_count, 2);
    assert_eq!(r.base_score, 14);

    // 3. QingYiSe + Double Luxury Seven Pairs (= 1 + 1 + 2 = 4 big hus = 28)
    let qys_7p = parse_hand("11112222334499m");
    let r = evaluate_hu(&qys_7p, &[], HuContext::default());
    assert!(r.can_hu);
    assert!(r.is_qing_yi_se && r.is_seven_pairs);
    assert_eq!(r.seven_pairs_quads, 2);
    assert_eq!(r.big_hu_count, 4);
    assert_eq!(r.base_score, 28);

    // 4. QuanQiuRen with 4 open melds (non-258 pair, self-draw allowed)
    let melds_open = vec![
        Meld { kind: MeldKind::Chi, tile: t("1m"), from_seat: 3, is_kai_gang: false },
        Meld { kind: MeldKind::Pon, tile: t("4p"), from_seat: 2, is_kai_gang: false },
        Meld { kind: MeldKind::MingGang, tile: t("7s"), from_seat: 1, is_kai_gang: false },
        Meld { kind: MeldKind::JiaGang, tile: t("9s"), from_seat: 2, is_kai_gang: false },
    ];
    let qqr = parse_hand("33m");
    let r = evaluate_hu(&qqr, &melds_open, HuContext { is_self_draw: true, ..Default::default() });
    assert!(r.can_hu && r.is_quan_qiu_ren);
    assert_eq!(r.big_hu_count, 1);
    assert_eq!(r.base_score, 7);

    // Fails if one meld is AnGang (non-258 pair)
    let mut melds_with_an = melds_open;
    melds_with_an[3].kind = MeldKind::AnGang;
    assert!(!evaluate_hu(&qqr, &melds_with_an, HuContext::default()).can_hu);
}

#[test]
fn test_shanten_changsha_routes() {
    let h0 = parse_hand("123456m 789p 2245s");
    assert_eq!(shanten_all(&h0, &[]).ping_hu, 0);

    let h_no258 = parse_hand("123456m 789p 3466s");
    assert!(shanten_all(&h_no258, &[]).ping_hu >= 1);

    let h_jjh = parse_hand("225588m 258p 2588s");
    assert_eq!(shanten_all(&h_jjh, &[]).jiang_jiang_hu, 0);

    let h_7p = parse_hand("11112233m 4455p 9s");
    assert_eq!(shanten_all(&h_7p, &[]).seven_pairs, 0);
}

#[test]
fn test_guoshui_classic_locking_and_self_draw_override() {
    // Carefully disjoint tile budgets (<=4 per tile)
    let deck = build_deck_with(
        [
            "5s 19m 1122p 112233s",   // Seat 0: has 5s
            "5s 789m 3344p 77889s",   // Seat 1: has 5s
            "123456m 789p 2246s",     // Seat 2: Tenpai waiting on 5s!
            "789m 5566p 137899s",     // Seat 3
        ],
        "8m",           // Dealer 0 14th tile
        &["3m", "5s"],  // Seat 1 draws 3m; Seat 2 draws 5s!
        &[],
    );
    let mut gs = GameState::from_deck(deck, 0, FastRng::seed_from_u64(123));

    // Seat 0 discards 5s -> Seat 2 offered Hu (DiHu!) and passes (GuoShui!)
    gs.step(Action::Discard(t("5s")).to_id());
    assert_eq!(gs.current_player(), Some(2));
    assert!(gs.legal_actions_mask()[Action::HU_ID]);
    gs.step(Action::Pass.to_id());
    assert!(gs.pass_hu_locked[2]);

    // Seat 1 draws 3m and discards 5s -> Seat 2 blocked from Hu by GuoShui (can only ChiMid or Pass)
    assert_eq!(gs.current_player(), Some(1));
    gs.step(Action::Discard(t("5s")).to_id());
    assert_eq!(gs.current_player(), Some(2));
    let mask = gs.legal_actions_mask();
    assert!(!mask[Action::HU_ID], "Seat 2 must be blocked by GuoShui!");
    assert!(mask[Action::CHI_MID_ID]);

    // Seat 2 passes Chi -> draws 5s -> GuoShui clears and self-draw Hu succeeds!
    gs.step(Action::Pass.to_id());
    assert_eq!(gs.current_player(), Some(2));
    assert!(!gs.pass_hu_locked[2]);
    assert!(gs.legal_actions_mask()[Action::HU_ID]);
    gs.step(Action::Hu.to_id());
    assert!(gs.is_terminal());
    assert!(gs.outcome.is_self_draw);
    assert_eq!(gs.outcome.winners, vec![2]);
}

#[test]
fn test_kai_gang_double_gang_kai_and_hand_lock() {
    let deck = build_deck_with(
        [
            "1111456m 789p 224s", // 4x1m used here ONLY
            "23789m 1234p 1789s",
            "23789m 1234p 1789s",
            "23789m 5566p 1789s",
        ],
        "5s",          // Dealer 14th -> waits on 3s and 6s after AnGang 1m!
        &[],
        &["6s", "3s"], // draw_from_tail pops 3s then 6s -> BOTH win!
    );
    let mut gs = GameState::from_deck(deck, 0, FastRng::seed_from_u64(7));
    assert!(gs.legal_actions_mask()[Action::KaiGang(t("1m")).to_id()]);

    let mut gs_pass = gs.clone();
    let pass_mask = gs_pass.legal_actions_mask();
    assert!(pass_mask[Action::PASS_ID], "Optional self actions must offer Pass");
    assert!(pass_mask[t("5s") as usize], "Pass must preserve legal discards");
    gs_pass.step(Action::Pass.to_id());
    let after_pass_mask = gs_pass.legal_actions_mask();
    assert!(!after_pass_mask[Action::HU_ID]);
    assert!(!after_pass_mask[Action::KaiGang(t("1m")).to_id()]);
    assert!(!after_pass_mask[Action::BuZhang(t("1m")).to_id()]);
    assert!(after_pass_mask[t("5s") as usize]);

    gs.step(Action::KaiGang(t("1m")).to_id());

    assert!(gs.gang_locked[0]);
    assert!(matches!(
        gs.phase,
        Phase::RespondKaiGangSelf { can_hu: [true, true], .. }
    ));
    gs.step(Action::Hu.to_id());
    assert!(gs.is_terminal());
    let hr = gs.outcome.hu_results[0].unwrap();
    assert_eq!(hr.big_hu_count, 2, "Double GangKai must count as 2 Big Hus");
    assert_eq!(hr.base_score, 14);
    assert_eq!(gs.outcome.base_rewards, [42, -14, -14, -14]);
}

#[test]
fn test_gang_pao_single_and_double_wins() {
    let deck = build_deck_with(
        [
            "1111456m 124p 789s", // Seat 0 can open a concealed kong of 1m.
            "234567m 789p 2245s", // Seat 1 can win on either 3s or 6s.
            "234567m 789p 2257s", // Seat 2 can win on 6s.
            "2389m 1234p 13789s",
        ],
        "9m",
        &["3p", "6p"],
        &["6s", "3s"],
    );
    let mut gs = GameState::from_deck(deck, 0, FastRng::seed_from_u64(7));
    gs.step(Action::KaiGang(t("1m")).to_id());

    let flipped_tiles = [t("3s"), t("6s")];
    assert!(matches!(
        &gs.phase,
        Phase::RespondGangPao {
            discarder: 0,
            flipped,
            responders,
            ..
        } if *flipped == flipped_tiles && responders.as_slice() == [1, 2]
    ));
    assert_eq!(gs.discards[0].as_slice(), flipped_tiles);
    assert_eq!(gs.current_player(), Some(1));
    let mask = gs.legal_actions_mask();
    assert!(mask[Action::HU_ID] && mask[Action::PASS_ID]);
    assert_eq!(mask.iter().filter(|&&legal| legal).count(), 2);

    let mut gs_all_pass = gs.clone();
    gs_all_pass.step(Action::Pass.to_id());
    assert_eq!(gs_all_pass.current_player(), Some(2));
    gs_all_pass.step(Action::Pass.to_id());
    assert_eq!(gs_all_pass.phase, Phase::PlayTurn { seat: 1 });
    assert_eq!(gs_all_pass.just_drew, Some(t("3p")));

    gs.step(Action::Hu.to_id());
    assert_eq!(gs.current_player(), Some(2));
    gs.step(Action::Hu.to_id());

    assert!(gs.is_terminal());
    assert!(!gs.outcome.is_self_draw);
    assert_eq!(gs.outcome.winners, vec![1, 2]);
    assert_eq!(gs.outcome.loser, Some(0));
    assert_eq!(gs.outcome.hu_results[1].unwrap().big_hu_count, 2);
    assert_eq!(gs.outcome.hu_results[2].unwrap().big_hu_count, 1);
    assert_eq!(gs.outcome.base_rewards, [-21, 14, 7, 0]);
    assert_eq!(gs.outcome.bird_seats, vec![2, 1]);
    assert_eq!(gs.outcome.eval_rewards, [-42, 28, 14, 0]);
}

#[test]
fn test_qiang_gang_hu_on_jia_bu() {
    // Seat 0 discards 9p; Seat 1 Pons 9p; Seat 1 discards 1s; ...
    // Simpler: directly set up Pon(9p) on Seat 0, Seat 0 holds 4th 9p and executes BuZhang(9p);
    // Seat 2 is waiting on 9p -> QiangGangHu (Big Hu = 7)!
    let deck = build_deck_with(
        [
            "9p 1122m 3344p 1122s",
            "123456m 78p 22555s", // Seat 1 waits on 9p (and 6p)
            "789m 1256p 346789s",
            "789m 1256p 346789s",
        ],
        "8m",
        &[],
        &[],
    );
    let mut gs = GameState::from_deck(deck, 0, FastRng::seed_from_u64(55));
    // Give Seat 0 an existing Pon(9p) by removing 3 unrelated tiles (22s + 1s) and adding Pon(9p)
    // Wait: let's keep 108-tile valid by replacing Seat 0's hand cleanly via real Pon flow:
    // Actually just inject a clean valid mid-game state where Seat 0 has Pon(9p) and holds 9p:
    gs.hands[0][t("1m") as usize] -= 2;
    gs.hands[0][t("2m") as usize] -= 1;
    gs.melds[0].push(Meld {
        kind: MeldKind::Pon,
        tile: t("9p"),
        from_seat: 3,
        is_kai_gang: false,
    });
    assert!(gs.legal_actions_mask()[Action::BuZhang(t("9p")).to_id()]);
    gs.step(Action::BuZhang(t("9p")).to_id());

    // Seat 1 should immediately be offered QiangGangHu!
    assert_eq!(gs.current_player(), Some(1));
    assert!(matches!(gs.phase, Phase::RespondQiangGang { .. }));
    assert!(gs.legal_actions_mask()[Action::HU_ID]);
    gs.step(Action::Hu.to_id());
    assert!(gs.is_terminal());
    assert_eq!(gs.outcome.winners, vec![1]);
    assert_eq!(gs.outcome.loser, Some(0));
    assert_eq!(gs.outcome.base_rewards, [-7, 7, 0, 0]);
}

#[test]
fn test_multi_hu_and_directional_birds() {
    let deck = build_deck_with(
        [
            "5s 9m 12233p 117799s",  // Seat 0 discards 5s (DiHu!)
            "123456m 789p 2246s",    // Seat 1 waits 5s
            "123456m 789p 8846s",    // Seat 2 waits 5s
            "789m 445566p 1379s",    // Seat 3
        ],
        "7m",
        &["1m", "2p"], // Two birds from head: 1m->anchor(0), 2p->seat(1)
        &[],
    );
    let mut gs = GameState::from_deck(deck, 0, FastRng::seed_from_u64(99));
    gs.step(Action::Discard(t("5s")).to_id());

    assert_eq!(gs.current_player(), Some(1));
    gs.step(Action::Hu.to_id());
    assert_eq!(gs.current_player(), Some(2));
    gs.step(Action::Hu.to_id());

    assert!(gs.is_terminal());
    assert_eq!(gs.outcome.winners, vec![1, 2]);
    assert_eq!(gs.outcome.loser, Some(0));
    // DiHu = 1 Big Hu (7 pts each)
    assert_eq!(gs.outcome.base_rewards, [-14, 7, 7, 0]);
    assert_eq!(gs.outcome.bird_seats, vec![0, 1]);
    // Winner 1 vs Loser 0: birds [0, 1] -> 2 hits -> 7 * 4 = 28
    // Winner 2 vs Loser 0: birds [0, 1] -> 1 hit (0) -> 7 * 2 = 14
    assert_eq!(gs.outcome.eval_rewards, [-42, 28, 14, 0]);
}

#[test]
fn test_haidi_ask_sea_and_2d6_birds() {
    // Fast-forward wall to 1 tile left (5s) and have Seat 1 Tenpai waiting on 5s -> HaidiLaoYue!
    let deck = build_deck_with(
        [
            "9m 12233p 117799s 3s",
            "123456m 789p 2246s", // Seat 1 waits 5s!
            "789m 445566p 1379s",
            "789m 445566p 1379s",
        ],
        "8m",
        &["5s"],
        &[],
    );
    let mut gs = GameState::from_deck(deck, 0, FastRng::seed_from_u64(2026));
    // Simulate end-of-round state with only the single 5s sea tile left
    gs.wall_tail = gs.wall_head + 1;
    gs.turn_count = 50;
    gs.player_draws = [14, 13, 13, 13];
    assert_eq!(gs.wall_rem(), 1);

    // Seat 0 discards 8m -> nobody claims -> enters AskSea starting at Seat 1
    gs.step(Action::Discard(t("8m")).to_id());
    assert!(matches!(gs.phase, Phase::AskSea { start_seat: 1, offset: 0 }));
    assert_eq!(gs.current_player(), Some(1));

    // Seat 1 draws Sea (5s) -> HaidiLaoYue Big Hu (7 base, 2d6 birds rolled twice)!
    gs.step(Action::DrawSea.to_id());
    assert_eq!(gs.wall_rem(), 0);
    assert!(gs.legal_actions_mask()[Action::HU_ID]);
    gs.step(Action::Hu.to_id());

    assert!(gs.is_terminal());
    assert_eq!(gs.outcome.base_rewards, [-7, 21, -7, -7]);
    assert_eq!(gs.outcome.bird_values.len(), 2);
    for &v in &gs.outcome.bird_values {
        assert!((2..=12).contains(&v), "Haidi 2d6 bird must be in 2..=12");
    }
    assert_eq!(gs.outcome.eval_rewards.iter().sum::<i32>(), 0);
}

#[test]
fn test_stress_2000_random_games_invariants() {
    let mut rng = FastRng::seed_from_u64(20261207);
    let mut hu_games = 0usize;
    let mut draw_games = 0usize;
    let mut multi_hu_games = 0usize;

    let t0 = Instant::now();
    let mut total_steps = 0usize;

    for g in 0..2000u64 {
        let mut gs = GameState::new(g + 1, (g as usize) % NUM_PLAYERS);
        let mut steps = 0usize;
        while !gs.is_terminal() {
            assert_eq!(
                gs.total_tiles_accounted(),
                TOTAL_TILES,
                "Tile conservation violated at game {} step {} phase {:?}",
                g,
                steps,
                gs.phase
            );
            let act = choose_random_action(&gs, &mut rng);
            gs.step(act);
            steps += 1;
            total_steps += 1;
            assert!(steps < 600, "Possible infinite loop in game {}", g);
        }

        let base_sum: i32 = gs.outcome.base_rewards.iter().sum();
        let eval_sum: i32 = gs.outcome.eval_rewards.iter().sum();
        assert_eq!(base_sum, 0);
        assert_eq!(eval_sum, 0);

        if gs.outcome.is_draw {
            draw_games += 1;
            assert_eq!(gs.outcome.base_rewards, [0, 0, 0, 0]);
            assert_eq!(gs.outcome.eval_rewards, [0, 0, 0, 0]);
        } else {
            hu_games += 1;
            assert_eq!(gs.outcome.bird_seats.len(), 2);
            if gs.outcome.winners.len() > 1 {
                multi_hu_games += 1;
            }
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    assert!(hu_games > 0 && draw_games > 100);
    println!(
        "Stress 2000 random games OK in {:.3}s ({:.0} steps/s): hu={}, draw={}, multi_hu={}",
        dt,
        total_steps as f64 / dt,
        hu_games,
        draw_games,
        multi_hu_games
    );
}

#[test]
fn test_heuristic_bot_strength_and_vec_env_throughput() {
    let mut rng = FastRng::seed_from_u64(777);
    let mut bot_total_base = 0i64;
    let mut bot_wins = 0usize;
    let n_games = 300;

    for g in 0..n_games {
        let bot_seat = g % NUM_PLAYERS;
        let mut gs = GameState::new(10_000 + g as u64, g % NUM_PLAYERS);
        while !gs.is_terminal() {
            let p = gs.current_player().unwrap();
            let act = if p == bot_seat {
                choose_heuristic_action(&gs)
            } else {
                choose_random_action(&gs, &mut rng)
            };
            gs.step(act);
        }
        bot_total_base += gs.outcome.base_rewards[bot_seat] as i64;
        if gs.outcome.winners.contains(&bot_seat) {
            bot_wins += 1;
        }
    }

    let avg_score = bot_total_base as f64 / n_games as f64;
    let win_rate = 100.0 * bot_wins as f64 / n_games as f64;
    println!(
        "Heuristic Bot vs 3 Random ({} games): win_rate={:.1}%, avg_base_score={:+.2}",
        n_games,
        win_rate,
        avg_score
    );
    assert!(win_rate > 60.0 && avg_score > 2.2);

    // 4 Heuristic Bots self-play sanity check (verify high Hu rate & Big Hus occur!)
    let mut h4_hu = 0usize;
    let mut h4_bighu = 0usize;
    for g in 0..200u64 {
        let mut gs = GameState::new(50_000 + g, (g as usize) % NUM_PLAYERS);
        while !gs.is_terminal() {
            let act = choose_heuristic_action(&gs);
            gs.step(act);
        }
        assert_eq!(gs.outcome.base_rewards.iter().sum::<i32>(), 0);
        assert_eq!(gs.outcome.eval_rewards.iter().sum::<i32>(), 0);
        if !gs.outcome.is_draw {
            h4_hu += 1;
            if gs.outcome.hu_results.iter().flatten().any(|r| r.big_hu_count > 0) {
                h4_bighu += 1;
            }
        }
    }
    println!(
        "4 Heuristic Bots (200 games): hu_rate={:.1}%, big_hu_games={}",
        100.0 * h4_hu as f64 / 200.0,
        h4_bighu
    );
    assert!(h4_hu > 120, "4 heuristic bots should Hu in >60% of games");

    // VecEnv throughput benchmark (512 envs x 200 steps on 8 threads)
    let mut venv = VecEnv::new(512, 42, 8);
    let t0 = Instant::now();
    let mut episodes_finished = 0usize;
    for _ in 0..200 {
        let acts: Vec<usize> = venv
            .envs
            .iter()
            .map(|e| choose_random_action(e, &mut rng))
            .collect();
        let batch = venv.step(&acts);
        episodes_finished += batch.dones.iter().filter(|&&d| d).count();
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "VecEnv 512x200 steps OK in {:.3}s ({:.0} env-steps/s, {} episodes)",
        dt,
        (512.0 * 200.0) / dt,
        episodes_finished
    );
    assert!(episodes_finished > 500);
}

#[test]
fn test_qishou_hu_all_patterns_and_stacking() {
    // 1. 大四喜 only
    let h_dsx = parse_hand("111125m 369p 2589s");
    let q_dsx = evaluate_qishou_hu(&h_dsx);
    assert_eq!(q_dsx.patterns, vec!["大四喜"]);
    assert_eq!(q_dsx.count, 1);
    assert_eq!(q_dsx.revealed_tiles, vec![t("1m"); 4]);

    // 2. 六六顺 only
    let h_lls = parse_hand("11125m 3336p 2589s");
    let q_lls = evaluate_qishou_hu(&h_lls);
    assert_eq!(q_lls.patterns, vec!["六六顺"]);
    assert_eq!(q_lls.count, 1);
    assert_eq!(q_lls.revealed_tiles.len(), 6);

    // 3. 板板胡 only (all 3 suits present, zero 2/5/8)
    let h_bbh = parse_hand("13467m 1346p 1379s");
    let q_bbh = evaluate_qishou_hu(&h_bbh);
    assert_eq!(q_bbh.patterns, vec!["板板胡"]);
    assert_eq!(q_bbh.count, 1);
    assert_eq!(q_bbh.revealed_tiles.len(), 13);

    // 4. 缺一色 only (has 2/5/8, no quads/2 triplets, missing s)
    let h_qys = parse_hand("1234567m 123589p");
    let q_qys = evaluate_qishou_hu(&h_qys);
    assert_eq!(q_qys.patterns, vec!["缺一色"]);
    assert_eq!(q_qys.count, 1);
    assert_eq!(q_qys.revealed_tiles.len(), 13);

    // 5. Multi-pattern stacking: 大四喜 + 板板胡 + 缺一色
    let h_stack = parse_hand("111134679m 1346p");
    let q_stack = evaluate_qishou_hu(&h_stack);
    assert_eq!(q_stack.count, 3);
    assert!(q_stack.patterns.contains(&"大四喜"));
    assert!(q_stack.patterns.contains(&"板板胡"));
    assert!(q_stack.patterns.contains(&"缺一色"));
    assert_eq!(q_stack.revealed_tiles.len(), 13);

    // 6. Clean hand -> no qishou hu
    let h_none = parse_hand("123456m 789p 1258s");
    let q_none = evaluate_qishou_hu(&h_none);
    assert_eq!(q_none.count, 0);
    assert!(q_none.revealed_tiles.is_empty());

    // 7. Full GameState deal: Seat 0 gets 大四喜 (+6, -2 each), Seat 1 gets 缺一色 (+6, -2 each)
    let deck = build_deck_with(
        [
            "111125m 369p 2589s", // Seat 0: 大四喜 (count=1)
            "2345678m 123456p",   // Seat 1: 缺一色 (count=1)
            "234567m 789p 1235s", // Seat 2: none
            "346789m 457p 1467s", // Seat 3: none
        ],
        "8s", // Dealer 14th (doesn't add another pattern for Seat 0)
        &[],
        &[],
    );
    let gs = GameState::from_deck(deck, 0, FastRng::seed_from_u64(42));
    assert!(!gs.is_terminal(), "Qishou Hu must NOT terminate the round");
    assert_eq!(gs.qishou_hus[0].count, 1);
    assert_eq!(gs.qishou_hus[1].count, 1);
    assert_eq!(gs.qishou_hus[2].count, 0);
    assert_eq!(gs.qishou_hus[3].count, 0);
    // Net rewards: Seat 0 gets +6 - 2 = +4, Seat 1 gets +6 - 2 = +4, Seats 2 & 3 get -4 each
    assert_eq!(gs.qishou_rewards, [4, 4, -4, -4]);
    assert_eq!(gs.qishou_rewards.iter().sum::<i32>(), 0);
}

#[test]
fn test_post_pon_jiagang_optional_and_last_kai_gang_record() {
    // Seat 0 discards 1m; Seat 1 holds 3x 1m and chooses Pon (keeping 4th 1m in hand!).
    // Immediately after Pon (just_drew == None), Seat 1 must be allowed BOTH to Discard (skip gang)
    // AND to BuZhang(1m) / KaiGang(1m)!
    let deck = build_deck_with(
        [
            "1m 2345m 6789p 1234s", // Seat 0 discards 1m
            "111m 456m 789p 2258s", // Seat 1 has 3x 1m -> Pon leaves 1x 1m in hand!
            "2345m 1234p 56789s",   // Seat 2
            "6789m 1234p 56789s",   // Seat 3
        ],
        "9m",
        &["9s", "3p", "7p", "8p"], // front draws
        &["6p", "5p"],             // tail pops 5p then 6p on KaiGang!
    );
    let mut gs = GameState::from_deck(deck, 0, FastRng::seed_from_u64(101));

    // Seat 0 discards 1m -> Seat 1 responds with Pon (not MingGang)
    gs.step(Action::Discard(t("1m")).to_id());
    assert_eq!(gs.current_player(), Some(1));
    assert!(gs.legal_actions_mask()[Action::PON_ID]);
    gs.step(Action::Pon.to_id());

    // Now Seat 1 is in PlayTurn with just_drew == None AND holds 4th 1m alongside Pon(1m)!
    assert_eq!(gs.current_player(), Some(1));
    assert_eq!(gs.just_drew, None);
    let mask_after_pon = gs.legal_actions_mask();
    assert!(
        mask_after_pon[Action::BU_ZHANG_BASE + t("1m") as usize],
        "Must allow optional JiaGang BuZhang right after Pon!"
    );
    assert!(
        mask_after_pon[Action::KAI_GANG_BASE + t("1m") as usize],
        "Must allow optional JiaGang KaiGang right after Pon!"
    );
    assert!(
        mask_after_pon[t("8s") as usize],
        "Must also allow choosing NOT to gang (discarding another tile)!"
    );

    // Clone 1: Choose KaiGang(1m) right after Pon -> verify last_kai_gang records BOTH flipped tiles!
    let mut gs_gang_now = gs.clone();
    gs_gang_now.step(Action::KaiGang(t("1m")).to_id());
    let rec = gs_gang_now
        .last_kai_gang
        .expect("last_kai_gang must be populated immediately after KaiGang!");
    assert_eq!(rec.seat, 1);
    assert_eq!(rec.gang_tile, t("1m"));
    assert_eq!(rec.flipped, [t("5p"), t("6p")]);
    assert_eq!(rec.seq, 1);

    // Clone 2: Choose NOT to gang (discard 8s), keep 1m in hand; next turn when Seat 1 draws,
    // JiaGang(1m) must STILL be offered optionally!
    gs.step(Action::Discard(t("8s")).to_id());
    // Seat 2 draws & discards something non-claimable, Seat 3 draws & discards, then Seat 0, then Seat 1
    let mut guard = 0;
    while gs.current_player() != Some(1) || !matches!(gs.phase, Phase::PlayTurn { seat: 1 }) {
        let m = gs.legal_actions_mask();
        let act = if m[Action::PASS_ID] {
            Action::PASS_ID
        } else {
            // discard any non-1m tile
            (0..27).find(|&i| m[i]).unwrap()
        };
        gs.step(act);
        guard += 1;
        assert!(guard < 30);
    }
    let mask_later = gs.legal_actions_mask();
    assert!(
        mask_later[Action::BU_ZHANG_BASE + t("1m") as usize],
        "Held 4th tile must remain optionally gangable on later turns!"
    );
    assert!(
        mask_later[Action::KAI_GANG_BASE + t("1m") as usize],
        "Held 4th tile must remain optionally KaiGang-able on later turns!"
    );
}

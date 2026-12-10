//! Complete Changsha Mahjong game state machine (V1 Research Spec).
//!
//! Features:
//! - Deterministic seeded PRNG
//! - 88-action unified discrete space with exact legal masks
//! - Full priority arbitration (Hu > Pon/BuZhang/KaiGang > Chi) + multi-Hu (一炮多响)
//! - Classic GuoShui (过水锁定)
//! - KaiGang (flip 2 tiles, lock hand, double GangKai / double GangPao) vs BuZhang
//! - Sea (海底) round-robin asking + HaidiLaoYue / HaidiPao
//! - Dual reward tracking:
//!     * `base_rewards`: clean zero-sum base score (2 / 7*k) for variance-free RL training
//!     * `eval_rewards`: exact directional 2-bird (2^m) + Haidi 2x2-dice roll for evaluation

use crate::hand_eval::{evaluate_hu, evaluate_qishou_hu, HuContext, HuResult, QishouHuInfo};
use crate::rng::FastRng;
use crate::tile::{
    rank_of, tile_number, Action, Meld, MeldKind, Tile, TileCounts, NUM_ACTIONS, NUM_PLAYERS,
    NUM_TILE_TYPES, TOTAL_TILES,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Active player has 14 - 3*melds tiles and must Hu, BuZhang, KaiGang, or Discard.
    PlayTurn { seat: usize },
    /// KaiGang actor flipped 2 tiles and can Hu on at least one of them.
    RespondKaiGangSelf {
        seat: usize,
        flipped: [Tile; 2],
        can_hu: [bool; 2],
    },
    /// Other players respond to a single discarded tile.
    RespondDiscard {
        discarder: usize,
        tile: Tile,
        is_haidi_pao: bool,
        is_di_hu: bool,
        responders: Vec<usize>,
        next_idx: usize,
        chosen: [Option<Action>; NUM_PLAYERS],
        had_hu_option: [bool; NUM_PLAYERS],
    },
    /// Other players respond to a JiaGang (BuZhang or KaiGang) with QiangGangHu.
    RespondQiangGang {
        actor: usize,
        tile: Tile,
        is_kai_gang: bool,
        responders: Vec<usize>,
        next_idx: usize,
        chosen: [Option<Action>; NUM_PLAYERS],
    },
    /// Other players respond to 2 tiles flipped & discarded by an unsuccessful KaiGang (GangPao).
    RespondGangPao {
        discarder: usize,
        flipped: [Tile; 2],
        responders: Vec<usize>,
        next_idx: usize,
        chosen: [Option<Action>; NUM_PLAYERS],
    },
    /// Wall has 1 tile remaining; ask players in CCW order starting at `start_seat`.
    AskSea {
        start_seat: usize,
        offset: usize,
    },
    /// Round has ended.
    Terminal,
}

#[derive(Clone, Debug, Default)]
pub struct RoundOutcome {
    pub is_draw: bool,
    pub is_self_draw: bool,
    pub winners: Vec<usize>,
    pub loser: Option<usize>,
    pub hu_results: [Option<HuResult>; NUM_PLAYERS],
    /// Clean base rewards for RL training (zero-sum, no bird variance).
    pub base_rewards: [i32; NUM_PLAYERS],
    /// Full evaluation rewards including directional 2-bird (2^m) & Haidi dice.
    pub eval_rewards: [i32; NUM_PLAYERS],
    /// Bird target seats hit (2 birds for any Hu round).
    pub bird_seats: Vec<usize>,
    /// Raw bird values (tile rank 1..=9 or 2d6 sum 2..=12).
    pub bird_values: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KaiGangFlipRecord {
    pub seat: usize,
    pub gang_tile: Tile,
    pub flipped: [Tile; 2],
    pub can_hu_self: [bool; 2],
    pub seq: u32,
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub rng: FastRng,
    pub dealer: usize,
    pub hands: [TileCounts; NUM_PLAYERS],
    pub melds: [Vec<Meld>; NUM_PLAYERS],
    pub discards: [Vec<Tile>; NUM_PLAYERS],
    /// Remaining wall buffer: live tiles are `wall[wall_head..wall_tail]`.
    pub wall: Vec<Tile>,
    pub wall_head: usize,
    pub wall_tail: usize,

    pub gang_locked: [bool; NUM_PLAYERS],
    pub pass_hu_locked: [bool; NUM_PLAYERS],
    pub player_draws: [u16; NUM_PLAYERS],

    /// Starting-hand Hu (起手胡) evaluations & zero-sum base payouts (2 pts per stack per loser).
    /// Does NOT affect main-hand RL `outcome.base_rewards` or stop the round.
    pub qishou_hus: [QishouHuInfo; NUM_PLAYERS],
    pub qishou_rewards: [i32; NUM_PLAYERS],

    /// Most recent KaiGang flip record (so UI can always show the 2 flipped tiles!).
    pub last_kai_gang: Option<KaiGangFlipRecord>,
    kai_gang_seq: u32,

    /// Tile just drawn on the current PlayTurn (`None` after Chi/Pon).
    pub just_drew: Option<Tile>,
    /// Whether the active player declined all optional self actions for this turn.
    passed_self_actions: bool,
    pub is_sea_draw: bool,
    pub any_meld_happened: bool,
    pub turn_count: u16,

    pub phase: Phase,
    pub outcome: RoundOutcome,
}

impl GameState {
    pub fn new(seed: u64, dealer: usize) -> Self {
        let mut rng = FastRng::seed_from_u64(seed);
        let mut deck = Vec::with_capacity(TOTAL_TILES);
        for t in 0..NUM_TILE_TYPES as Tile {
            for _ in 0..4 {
                deck.push(t);
            }
        }
        rng.shuffle(&mut deck);
        Self::from_deck(deck, dealer, rng)
    }

    /// Construct a deterministic GameState from a pre-arranged 108-tile deck (for unit tests).
    /// Dealing order: 13 tiles to each seat 0..4, then 14th tile to `dealer`, remainder is wall.
    pub fn from_deck(deck: Vec<Tile>, dealer: usize, rng: FastRng) -> Self {
        assert_eq!(deck.len(), TOTAL_TILES);
        let dealer = dealer % NUM_PLAYERS;
        let mut hands = [[0u8; NUM_TILE_TYPES]; NUM_PLAYERS];
        let mut idx = 0usize;
        for seat in 0..NUM_PLAYERS {
            for _ in 0..13 {
                hands[seat][deck[idx] as usize] += 1;
                idx += 1;
            }
        }
        let dealer_14th = deck[idx];
        hands[dealer][dealer_14th as usize] += 1;
        idx += 1;

        let wall = deck[idx..].to_vec();
        let wall_tail = wall.len();
        let mut player_draws = [0u16; NUM_PLAYERS];
        player_draws[dealer] = 1;

        // Evaluate Changsha starting-hand Hu (起手胡) for all 4 seats (zero-sum, 2 pts per stack per loser)
        let qishou_hus: [QishouHuInfo; NUM_PLAYERS] = [
            evaluate_qishou_hu(&hands[0]),
            evaluate_qishou_hu(&hands[1]),
            evaluate_qishou_hu(&hands[2]),
            evaluate_qishou_hu(&hands[3]),
        ];
        let mut qishou_rewards = [0i32; NUM_PLAYERS];
        for winner in 0..NUM_PLAYERS {
            let cnt = qishou_hus[winner].count as i32;
            if cnt > 0 {
                let per_loser = 2 * cnt;
                for loser in 0..NUM_PLAYERS {
                    if loser == winner {
                        continue;
                    }
                    qishou_rewards[loser] -= per_loser;
                    qishou_rewards[winner] += per_loser;
                }
            }
        }

        Self {
            rng,
            dealer,
            hands,
            melds: Default::default(),
            discards: Default::default(),
            wall,
            wall_head: 0,
            wall_tail,
            gang_locked: [false; NUM_PLAYERS],
            pass_hu_locked: [false; NUM_PLAYERS],
            player_draws,
            qishou_hus,
            qishou_rewards,
            last_kai_gang: None,
            kai_gang_seq: 0,
            just_drew: Some(dealer_14th),
            passed_self_actions: false,
            is_sea_draw: false,
            any_meld_happened: false,
            turn_count: 0,
            phase: Phase::PlayTurn { seat: dealer },
            outcome: RoundOutcome::default(),
        }
    }

    #[inline]
    pub fn wall_rem(&self) -> usize {
        self.wall_tail - self.wall_head
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        matches!(self.phase, Phase::Terminal)
    }

    /// Seat of the player who must act next (`None` if terminal).
    pub fn current_player(&self) -> Option<usize> {
        match &self.phase {
            Phase::PlayTurn { seat } => Some(*seat),
            Phase::RespondKaiGangSelf { seat, .. } => Some(*seat),
            Phase::RespondDiscard {
                responders,
                next_idx,
                ..
            } => Some(responders[*next_idx]),
            Phase::RespondQiangGang {
                responders,
                next_idx,
                ..
            } => Some(responders[*next_idx]),
            Phase::RespondGangPao {
                responders,
                next_idx,
                ..
            } => Some(responders[*next_idx]),
            Phase::AskSea { start_seat, offset } => Some((start_seat + offset) % NUM_PLAYERS),
            Phase::Terminal => None,
        }
    }

    fn self_draw_context(&self, seat: usize) -> HuContext {
        HuContext {
            is_self_draw: true,
            is_tian_hu: self.turn_count == 0 && seat == self.dealer && !self.any_meld_happened,
            is_di_hu: !self.any_meld_happened
                && seat != self.dealer
                && self.player_draws[seat] == 1,
            is_haidi_laoyue: self.is_sea_draw,
            ..HuContext::default()
        }
    }

    /// Exact legal action mask over the 88-action unified space for `current_player()`.
    pub fn legal_actions_mask(&self) -> [bool; NUM_ACTIONS] {
        let mut mask = [false; NUM_ACTIONS];
        match &self.phase {
            Phase::Terminal => {}
            Phase::PlayTurn { seat } => {
                let s = *seat;
                let hand = &self.hands[s];
                let melds = &self.melds[s];

                if let Some(drawn) = self.just_drew {
                    // Self-draw Hu is always checked (never blocked by pass_hu_locked)
                    let ctx = self.self_draw_context(s);
                    let can_hu = evaluate_hu(hand, melds, ctx).can_hu;
                    if can_hu && !self.passed_self_actions {
                        mask[Action::HU_ID] = true;
                    }

                    if self.gang_locked[s] {
                        // Locked hand: can only discard drawn tile, Hu, or JiaGang with drawn tile (does not mutate concealed waits)
                        mask[drawn as usize] = true;
                        if !self.passed_self_actions
                            && self.wall_rem() >= 3
                            && melds
                                .iter()
                                .any(|m| m.kind == MeldKind::Pon && m.tile == drawn)
                        {
                            mask[Action::KAI_GANG_BASE + drawn as usize] = true;
                        }
                    } else {
                        // Normal PlayTurn after draw: any discard in hand + any valid BuZhang / KaiGang
                        for t in 0..NUM_TILE_TYPES {
                            if hand[t] > 0 {
                                mask[t] = true;
                            }
                        }
                        let can_bu = self.wall_rem() >= 2 && !self.is_sea_draw;
                        let can_kai = self.wall_rem() >= 3 && !self.is_sea_draw;
                        if !self.passed_self_actions && (can_bu || can_kai) {
                            for t in 0..NUM_TILE_TYPES {
                                let is_an = hand[t] == 4;
                                let is_jia = hand[t] >= 1
                                    && melds.iter().any(|m| {
                                        m.kind == MeldKind::Pon && m.tile == t as Tile
                                    });
                                if is_an || is_jia {
                                    if can_bu {
                                        mask[Action::BU_ZHANG_BASE + t] = true;
                                    }
                                    if can_kai {
                                        mask[Action::KAI_GANG_BASE + t] = true;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Right after Chi or Pon: player can discard any tile in hand,
                    // AND (if not gang_locked) may ALSO choose to BuZhang / KaiGang any AnGang or JiaGang in hand!
                    for t in 0..NUM_TILE_TYPES {
                        if hand[t] > 0 {
                            mask[t] = true;
                        }
                    }
                    if !self.passed_self_actions && !self.gang_locked[s] && !self.is_sea_draw {
                        let can_bu = self.wall_rem() >= 2;
                        let can_kai = self.wall_rem() >= 3;
                        if can_bu || can_kai {
                            for t in 0..NUM_TILE_TYPES {
                                let is_an = hand[t] == 4;
                                let is_jia = hand[t] >= 1
                                    && melds.iter().any(|m| {
                                        m.kind == MeldKind::Pon && m.tile == t as Tile
                                    });
                                if is_an || is_jia {
                                    if can_bu {
                                        mask[Action::BU_ZHANG_BASE + t] = true;
                                    }
                                    if can_kai {
                                        mask[Action::KAI_GANG_BASE + t] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if !self.passed_self_actions
                    && (mask[Action::HU_ID]
                        || mask[Action::BU_ZHANG_BASE..Action::KAI_GANG_BASE + NUM_TILE_TYPES]
                            .iter()
                            .any(|&allowed| allowed))
                {
                    mask[Action::PASS_ID] = true;
                }
            }
            Phase::RespondKaiGangSelf { .. } => {
                mask[Action::HU_ID] = true;
                mask[Action::PASS_ID] = true;
            }
            Phase::RespondDiscard {
                discarder,
                tile,
                is_haidi_pao,
                is_di_hu,
                responders,
                next_idx,
                ..
            } => {
                let seat = responders[*next_idx];
                self.fill_discard_response_mask(
                    seat,
                    *discarder,
                    *tile,
                    *is_haidi_pao,
                    *is_di_hu,
                    &mut mask,
                );
            }
            Phase::RespondQiangGang { .. } | Phase::RespondGangPao { .. } => {
                mask[Action::HU_ID] = true;
                mask[Action::PASS_ID] = true;
            }
            Phase::AskSea { .. } => {
                mask[Action::DRAW_SEA_ID] = true;
                mask[Action::PASS_ID] = true;
            }
        }
        mask
    }

    fn fill_discard_response_mask(
        &self,
        seat: usize,
        discarder: usize,
        tile: Tile,
        is_haidi_pao: bool,
        is_di_hu: bool,
        mask: &mut [bool; NUM_ACTIONS],
    ) {
        mask[Action::PASS_ID] = true;
        let hand = &self.hands[seat];
        let melds = &self.melds[seat];

        if !self.pass_hu_locked[seat] {
            let mut test = *hand;
            test[tile as usize] += 1;
            let ctx = HuContext {
                is_haidi_pao,
                is_di_hu,
                ..HuContext::default()
            };
            if evaluate_hu(&test, melds, ctx).can_hu {
                mask[Action::HU_ID] = true;
            }
        }

        if is_haidi_pao || self.gang_locked[seat] {
            return;
        }

        // Pon / MingBuZhang / MingKaiGang
        if hand[tile as usize] >= 2 {
            mask[Action::PON_ID] = true;
        }
        if hand[tile as usize] == 3 {
            if self.wall_rem() >= 2 {
                mask[Action::BU_ZHANG_BASE + tile as usize] = true;
            }
            if self.wall_rem() >= 3 {
                mask[Action::KAI_GANG_BASE + tile as usize] = true;
            }
        }

        // Chi (only next seat after discarder)
        if seat == (discarder + 1) % NUM_PLAYERS {
            let r = rank_of(tile);
            let t = tile as usize;
            if r <= 6 && hand[t + 1] >= 1 && hand[t + 2] >= 1 {
                mask[Action::CHI_LEFT_ID] = true;
            }
            if r >= 1 && r <= 7 && hand[t - 1] >= 1 && hand[t + 1] >= 1 {
                mask[Action::CHI_MID_ID] = true;
            }
            if r >= 2 && hand[t - 2] >= 1 && hand[t - 1] >= 1 {
                mask[Action::CHI_RIGHT_ID] = true;
            }
        }
    }

    /// Execute `action_id` for `current_player()`. Panics if illegal (enforces strict correctness).
    pub fn step(&mut self, action_id: usize) {
        let mask = self.legal_actions_mask();
        assert!(
            action_id < NUM_ACTIONS && mask[action_id],
            "Illegal action {} in phase {:?} for player {:?}",
            action_id,
            self.phase,
            self.current_player()
        );
        let action = Action::from_id(action_id).unwrap();

        match self.phase.clone() {
            Phase::PlayTurn { seat } => self.step_play_turn(seat, action),
            Phase::RespondKaiGangSelf {
                seat,
                flipped,
                can_hu,
            } => self.step_respond_kai_gang_self(seat, flipped, can_hu, action),
            Phase::RespondDiscard {
                discarder,
                tile,
                is_haidi_pao,
                is_di_hu,
                responders,
                next_idx,
                mut chosen,
                had_hu_option,
            } => {
                let seat = responders[next_idx];
                if had_hu_option[seat] && action != Action::Hu {
                    self.pass_hu_locked[seat] = true;
                }
                chosen[seat] = Some(action);
                if next_idx + 1 < responders.len() {
                    self.phase = Phase::RespondDiscard {
                        discarder,
                        tile,
                        is_haidi_pao,
                        is_di_hu,
                        responders,
                        next_idx: next_idx + 1,
                        chosen,
                        had_hu_option,
                    };
                } else {
                    self.resolve_discard_responses(discarder, tile, is_haidi_pao, is_di_hu, chosen);
                }
            }
            Phase::RespondQiangGang {
                actor,
                tile,
                is_kai_gang,
                responders,
                next_idx,
                mut chosen,
            } => {
                let seat = responders[next_idx];
                if action != Action::Hu {
                    self.pass_hu_locked[seat] = true;
                }
                chosen[seat] = Some(action);
                if next_idx + 1 < responders.len() {
                    self.phase = Phase::RespondQiangGang {
                        actor,
                        tile,
                        is_kai_gang,
                        responders,
                        next_idx: next_idx + 1,
                        chosen,
                    };
                } else {
                    self.resolve_qiang_gang(actor, tile, is_kai_gang, chosen);
                }
            }
            Phase::RespondGangPao {
                discarder,
                flipped,
                responders,
                next_idx,
                mut chosen,
            } => {
                let seat = responders[next_idx];
                if action != Action::Hu {
                    self.pass_hu_locked[seat] = true;
                }
                chosen[seat] = Some(action);
                if next_idx + 1 < responders.len() {
                    self.phase = Phase::RespondGangPao {
                        discarder,
                        flipped,
                        responders,
                        next_idx: next_idx + 1,
                        chosen,
                    };
                } else {
                    self.resolve_gang_pao(discarder, flipped, chosen);
                }
            }
            Phase::AskSea { start_seat, offset } => {
                let seat = (start_seat + offset) % NUM_PLAYERS;
                match action {
                    Action::DrawSea => {
                        let t = self.draw_from_head();
                        self.hands[seat][t as usize] += 1;
                        self.pass_hu_locked[seat] = false;
                        self.player_draws[seat] += 1;
                        self.just_drew = Some(t);
                        self.passed_self_actions = false;
                        self.is_sea_draw = true;
                        self.phase = Phase::PlayTurn { seat };
                    }
                    Action::Pass => {
                        if offset + 1 < NUM_PLAYERS {
                            self.phase = Phase::AskSea {
                                start_seat,
                                offset: offset + 1,
                            };
                        } else {
                            self.finish_draw();
                        }
                    }
                    _ => unreachable!(),
                }
            }
            Phase::Terminal => unreachable!(),
        }
    }

    fn step_play_turn(&mut self, seat: usize, action: Action) {
        match action {
            Action::Pass => self.passed_self_actions = true,
            Action::Hu => {
                let ctx = self.self_draw_context(seat);
                let res = evaluate_hu(&self.hands[seat], &self.melds[seat], ctx);
                debug_assert!(res.can_hu);
                self.finish_self_draw_hu(seat, res);
            }
            Action::Discard(t) => {
                self.passed_self_actions = false;
                self.hands[seat][t as usize] -= 1;
                self.discards[seat].push(t);
                let was_sea = self.is_sea_draw;
                let is_di_hu =
                    self.turn_count == 0 && seat == self.dealer && !self.any_meld_happened;
                self.turn_count += 1;
                self.just_drew = None;
                self.is_sea_draw = false;
                self.pass_hu_locked[seat] = false;

                let mut responders = Vec::with_capacity(3);
                let mut had_hu_option = [false; NUM_PLAYERS];
                for step in 1..NUM_PLAYERS {
                    let other = (seat + step) % NUM_PLAYERS;
                    let mut m = [false; NUM_ACTIONS];
                    self.fill_discard_response_mask(other, seat, t, was_sea, is_di_hu, &mut m);
                    let has_non_pass = m.iter().enumerate().any(|(id, &ok)| ok && id != Action::PASS_ID);
                    if has_non_pass {
                        had_hu_option[other] = m[Action::HU_ID];
                        responders.push(other);
                    }
                }

                if responders.is_empty() {
                    if was_sea {
                        self.finish_draw();
                    } else {
                        self.advance_to_draw((seat + 1) % NUM_PLAYERS);
                    }
                } else {
                    self.phase = Phase::RespondDiscard {
                        discarder: seat,
                        tile: t,
                        is_haidi_pao: was_sea,
                        is_di_hu,
                        responders,
                        next_idx: 0,
                        chosen: [None; NUM_PLAYERS],
                        had_hu_option,
                    };
                }
            }
            Action::BuZhang(t) => {
                self.execute_self_gang(seat, t, false);
            }
            Action::KaiGang(t) => {
                self.execute_self_gang(seat, t, true);
            }
            _ => unreachable!(),
        }
    }

    fn execute_self_gang(&mut self, seat: usize, t: Tile, is_kai_gang: bool) {
        self.passed_self_actions = false;
        self.just_drew = None;
        self.is_sea_draw = false;
        self.any_meld_happened = true;

        if self.hands[seat][t as usize] == 4 {
            // AnGang (no QiangGangHu allowed on AnGang)
            self.hands[seat][t as usize] = 0;
            self.melds[seat].push(Meld {
                kind: MeldKind::AnGang,
                tile: t,
                from_seat: seat as u8,
                is_kai_gang,
            });
            if is_kai_gang {
                self.gang_locked[seat] = true;
                self.trigger_kai_gang_flip(seat, t);
            } else {
                self.draw_bu_zhang_tile(seat);
            }
        } else {
            // JiaGang: check QiangGangHu first!
            let mut responders = Vec::with_capacity(3);
            let ctx = HuContext {
                is_qiang_gang: true,
                ..HuContext::default()
            };
            for step in 1..NUM_PLAYERS {
                let other = (seat + step) % NUM_PLAYERS;
                if !self.pass_hu_locked[other] {
                    let mut test = self.hands[other];
                    test[t as usize] += 1;
                    if evaluate_hu(&test, &self.melds[other], ctx).can_hu {
                        responders.push(other);
                    }
                }
            }
            if responders.is_empty() {
                self.complete_jia_gang(seat, t, is_kai_gang);
            } else {
                self.phase = Phase::RespondQiangGang {
                    actor: seat,
                    tile: t,
                    is_kai_gang,
                    responders,
                    next_idx: 0,
                    chosen: [None; NUM_PLAYERS],
                };
            }
        }
    }

    fn complete_jia_gang(&mut self, seat: usize, t: Tile, is_kai_gang: bool) {
        self.hands[seat][t as usize] -= 1;
        let pon = self.melds[seat]
            .iter_mut()
            .find(|m| m.kind == MeldKind::Pon && m.tile == t)
            .expect("Missing Pon for JiaGang");
        pon.kind = MeldKind::JiaGang;
        pon.is_kai_gang = is_kai_gang;

        if is_kai_gang {
            self.gang_locked[seat] = true;
            self.trigger_kai_gang_flip(seat, t);
        } else {
            self.draw_bu_zhang_tile(seat);
        }
    }

    fn draw_bu_zhang_tile(&mut self, seat: usize) {
        let drawn = self.draw_from_tail();
        self.hands[seat][drawn as usize] += 1;
        self.pass_hu_locked[seat] = false;
        self.player_draws[seat] += 1;
        self.just_drew = Some(drawn);
        self.passed_self_actions = false;
        self.is_sea_draw = false;
        self.phase = Phase::PlayTurn { seat };
    }

    fn trigger_kai_gang_flip(&mut self, seat: usize, gang_tile: Tile) {
        let t1 = self.draw_from_tail();
        let t2 = self.draw_from_tail();
        let flipped = [t1, t2];

        let mut can_hu = [false; 2];
        let ctx = HuContext {
            is_self_draw: true,
            gang_kai_count: 1,
            ..HuContext::default()
        };
        for i in 0..2 {
            let mut test = self.hands[seat];
            test[flipped[i] as usize] += 1;
            can_hu[i] = evaluate_hu(&test, &self.melds[seat], ctx).can_hu;
        }

        self.kai_gang_seq = self.kai_gang_seq.wrapping_add(1);
        self.last_kai_gang = Some(KaiGangFlipRecord {
            seat,
            gang_tile,
            flipped,
            can_hu_self: can_hu,
            seq: self.kai_gang_seq,
        });

        if can_hu[0] || can_hu[1] {
            self.phase = Phase::RespondKaiGangSelf {
                seat,
                flipped,
                can_hu,
            };
        } else {
            self.discard_kai_gang_flipped(seat, flipped);
        }
    }

    fn step_respond_kai_gang_self(
        &mut self,
        seat: usize,
        flipped: [Tile; 2],
        can_hu: [bool; 2],
        action: Action,
    ) {
        match action {
            Action::Hu => {
                let res = self.evaluate_two_tile_hu(
                    seat,
                    flipped,
                    true, // gang_kai
                );
                debug_assert!(res.can_hu);
                self.finish_self_draw_hu(seat, res);
            }
            Action::Pass => {
                let _ = can_hu;
                self.discard_kai_gang_flipped(seat, flipped);
            }
            _ => unreachable!(),
        }
    }

    /// Evaluate Hu over 2 flipped KaiGang tiles (either self-draw GangKai or opponent GangPao).
    /// If both tiles win, timing Big Hu count is 2 plus the higher pattern Big Hu of the two.
    fn evaluate_two_tile_hu(&self, seat: usize, flipped: [Tile; 2], is_gang_kai: bool) -> HuResult {
        let base_ctx = if is_gang_kai {
            HuContext {
                is_self_draw: true,
                gang_kai_count: 1,
                ..HuContext::default()
            }
        } else {
            HuContext {
                gang_pao_count: 1,
                ..HuContext::default()
            }
        };

        let mut r = [HuResult::default(); 2];
        for i in 0..2 {
            let mut test = self.hands[seat];
            test[flipped[i] as usize] += 1;
            r[i] = evaluate_hu(&test, &self.melds[seat], base_ctx);
        }

        match (r[0].can_hu, r[1].can_hu) {
            (true, true) => {
                // Take the richer pattern result and add +1 for the second winning tile
                let mut best = if r[0].big_hu_count >= r[1].big_hu_count {
                    r[0]
                } else {
                    r[1]
                };
                best.big_hu_count += 1;
                best.base_score = 7 * (best.big_hu_count as i32);
                best
            }
            (true, false) => r[0],
            (false, true) => r[1],
            (false, false) => HuResult::default(),
        }
    }

    fn discard_kai_gang_flipped(&mut self, seat: usize, flipped: [Tile; 2]) {
        self.discards[seat].push(flipped[0]);
        self.discards[seat].push(flipped[1]);

        let mut responders = Vec::with_capacity(3);
        for step in 1..NUM_PLAYERS {
            let other = (seat + step) % NUM_PLAYERS;
            if !self.pass_hu_locked[other]
                && self.evaluate_two_tile_hu(other, flipped, false).can_hu
            {
                responders.push(other);
            }
        }

        if responders.is_empty() {
            self.advance_to_draw((seat + 1) % NUM_PLAYERS);
        } else {
            self.phase = Phase::RespondGangPao {
                discarder: seat,
                flipped,
                responders,
                next_idx: 0,
                chosen: [None; NUM_PLAYERS],
            };
        }
    }

    fn resolve_discard_responses(
        &mut self,
        discarder: usize,
        tile: Tile,
        is_haidi_pao: bool,
        is_di_hu: bool,
        chosen: [Option<Action>; NUM_PLAYERS],
    ) {
        // Priority 1: Hu (multi-Hu supported)
        let mut winners = Vec::new();
        for step in 1..NUM_PLAYERS {
            let p = (discarder + step) % NUM_PLAYERS;
            if chosen[p] == Some(Action::Hu) {
                winners.push(p);
            }
        }
        if !winners.is_empty() {
            let ctx = HuContext {
                is_haidi_pao,
                is_di_hu,
                ..HuContext::default()
            };
            let mut results = [None; NUM_PLAYERS];
            for &w in &winners {
                let mut test = self.hands[w];
                test[tile as usize] += 1;
                let res = evaluate_hu(&test, &self.melds[w], ctx);
                debug_assert!(res.can_hu);
                results[w] = Some(res);
            }
            self.finish_discard_hu(discarder, winners, results);
            return;
        }

        // Priority 2: Pon / MingBuZhang / MingKaiGang
        for step in 1..NUM_PLAYERS {
            let p = (discarder + step) % NUM_PLAYERS;
            match chosen[p] {
                Some(Action::Pon) => {
                    let popped = self.discards[discarder].pop();
                    debug_assert_eq!(popped, Some(tile));
                    self.hands[p][tile as usize] -= 2;
                    self.melds[p].push(Meld {
                        kind: MeldKind::Pon,
                        tile,
                        from_seat: discarder as u8,
                        is_kai_gang: false,
                    });
                    self.any_meld_happened = true;
                    self.pass_hu_locked[p] = false;
                    self.just_drew = None;
                    self.passed_self_actions = false;
                    self.is_sea_draw = false;
                    self.phase = Phase::PlayTurn { seat: p };
                    return;
                }
                Some(Action::BuZhang(t)) => {
                    debug_assert_eq!(t, tile);
                    let popped = self.discards[discarder].pop();
                    debug_assert_eq!(popped, Some(tile));
                    self.hands[p][tile as usize] -= 3;
                    self.melds[p].push(Meld {
                        kind: MeldKind::MingGang,
                        tile,
                        from_seat: discarder as u8,
                        is_kai_gang: false,
                    });
                    self.any_meld_happened = true;
                    self.draw_bu_zhang_tile(p);
                    return;
                }
                Some(Action::KaiGang(t)) => {
                    debug_assert_eq!(t, tile);
                    let popped = self.discards[discarder].pop();
                    debug_assert_eq!(popped, Some(tile));
                    self.hands[p][tile as usize] -= 3;
                    self.melds[p].push(Meld {
                        kind: MeldKind::MingGang,
                        tile,
                        from_seat: discarder as u8,
                        is_kai_gang: true,
                    });
                    self.any_meld_happened = true;
                    self.pass_hu_locked[p] = false;
                    self.gang_locked[p] = true;
                    self.trigger_kai_gang_flip(p, tile);
                    return;
                }
                _ => {}
            }
        }

        // Priority 3: Chi (next seat only)
        let next = (discarder + 1) % NUM_PLAYERS;
        match chosen[next] {
            Some(Action::ChiLeft) => {
                let popped = self.discards[discarder].pop();
                debug_assert_eq!(popped, Some(tile));
                self.hands[next][(tile + 1) as usize] -= 1;
                self.hands[next][(tile + 2) as usize] -= 1;
                self.melds[next].push(Meld {
                    kind: MeldKind::Chi,
                    tile,
                    from_seat: discarder as u8,
                    is_kai_gang: false,
                });
                self.any_meld_happened = true;
                self.pass_hu_locked[next] = false;
                self.just_drew = None;
                self.passed_self_actions = false;
                self.is_sea_draw = false;
                self.phase = Phase::PlayTurn { seat: next };
                return;
            }
            Some(Action::ChiMid) => {
                let popped = self.discards[discarder].pop();
                debug_assert_eq!(popped, Some(tile));
                self.hands[next][(tile - 1) as usize] -= 1;
                self.hands[next][(tile + 1) as usize] -= 1;
                self.melds[next].push(Meld {
                    kind: MeldKind::Chi,
                    tile: tile - 1,
                    from_seat: discarder as u8,
                    is_kai_gang: false,
                });
                self.any_meld_happened = true;
                self.pass_hu_locked[next] = false;
                self.just_drew = None;
                self.passed_self_actions = false;
                self.is_sea_draw = false;
                self.phase = Phase::PlayTurn { seat: next };
                return;
            }
            Some(Action::ChiRight) => {
                let popped = self.discards[discarder].pop();
                debug_assert_eq!(popped, Some(tile));
                self.hands[next][(tile - 2) as usize] -= 1;
                self.hands[next][(tile - 1) as usize] -= 1;
                self.melds[next].push(Meld {
                    kind: MeldKind::Chi,
                    tile: tile - 2,
                    from_seat: discarder as u8,
                    is_kai_gang: false,
                });
                self.any_meld_happened = true;
                self.pass_hu_locked[next] = false;
                self.just_drew = None;
                self.passed_self_actions = false;
                self.is_sea_draw = false;
                self.phase = Phase::PlayTurn { seat: next };
                return;
            }
            _ => {}
        }

        // All passed
        if is_haidi_pao {
            self.finish_draw();
        } else {
            self.advance_to_draw(next);
        }
    }

    fn resolve_qiang_gang(
        &mut self,
        actor: usize,
        tile: Tile,
        is_kai_gang: bool,
        chosen: [Option<Action>; NUM_PLAYERS],
    ) {
        let mut winners = Vec::new();
        for step in 1..NUM_PLAYERS {
            let p = (actor + step) % NUM_PLAYERS;
            if chosen[p] == Some(Action::Hu) {
                winners.push(p);
            }
        }
        if !winners.is_empty() {
            let ctx = HuContext {
                is_qiang_gang: true,
                ..HuContext::default()
            };
            let mut results = [None; NUM_PLAYERS];
            for &w in &winners {
                let mut test = self.hands[w];
                test[tile as usize] += 1;
                let res = evaluate_hu(&test, &self.melds[w], ctx);
                debug_assert!(res.can_hu);
                results[w] = Some(res);
            }
            self.finish_discard_hu(actor, winners, results);
        } else {
            self.complete_jia_gang(actor, tile, is_kai_gang);
        }
    }

    fn resolve_gang_pao(
        &mut self,
        discarder: usize,
        flipped: [Tile; 2],
        chosen: [Option<Action>; NUM_PLAYERS],
    ) {
        let mut winners = Vec::new();
        for step in 1..NUM_PLAYERS {
            let p = (discarder + step) % NUM_PLAYERS;
            if chosen[p] == Some(Action::Hu) {
                winners.push(p);
            }
        }
        if !winners.is_empty() {
            let mut results = [None; NUM_PLAYERS];
            for &w in &winners {
                let res = self.evaluate_two_tile_hu(w, flipped, false);
                debug_assert!(res.can_hu);
                results[w] = Some(res);
            }
            self.finish_discard_hu(discarder, winners, results);
        } else {
            self.advance_to_draw((discarder + 1) % NUM_PLAYERS);
        }
    }

    fn advance_to_draw(&mut self, seat: usize) {
        let rem = self.wall_rem();
        if rem == 0 {
            self.finish_draw();
        } else if rem == 1 {
            self.phase = Phase::AskSea {
                start_seat: seat,
                offset: 0,
            };
        } else {
            let t = self.draw_from_head();
            self.hands[seat][t as usize] += 1;
            self.pass_hu_locked[seat] = false;
            self.player_draws[seat] += 1;
            self.just_drew = Some(t);
            self.passed_self_actions = false;
            self.is_sea_draw = false;
            self.phase = Phase::PlayTurn { seat };
        }
    }

    #[inline]
    fn draw_from_head(&mut self) -> Tile {
        debug_assert!(self.wall_head < self.wall_tail);
        let t = self.wall[self.wall_head];
        self.wall_head += 1;
        t
    }

    #[inline]
    fn draw_from_tail(&mut self) -> Tile {
        debug_assert!(self.wall_head < self.wall_tail);
        self.wall_tail -= 1;
        self.wall[self.wall_tail]
    }

    // ========================================================================
    // Settlement (Base Rewards + Exact Directional 2-Bird 2^m Evaluation)
    // ========================================================================

    /// Draw 2 directional birds relative to `anchor` seat (CCW: 1/5/9=anchor, 2/6/10=+1, 3/7/11=+2, 4/8/12=+3).
    fn sample_two_birds(&mut self, anchor: usize) -> (Vec<usize>, Vec<u8>) {
        let mut seats = Vec::with_capacity(2);
        let mut values = Vec::with_capacity(2);
        for _ in 0..2 {
            let v = if self.wall_rem() > 0 {
                let t = self.draw_from_head();
                tile_number(t)
            } else {
                // Haidi / empty wall: roll two 6-sided dice (sum in 2..=12)
                self.rng.roll_d6() + self.rng.roll_d6()
            };
            let offset = ((v - 1) % 4) as usize;
            seats.push((anchor + offset) % NUM_PLAYERS);
            values.push(v);
        }
        (seats, values)
    }

    fn bird_multiplier(bird_seats: &[usize], winner: usize, loser: usize) -> i32 {
        let mut hits = 0u32;
        for &b in bird_seats {
            if b == winner || b == loser {
                hits += 1;
            }
        }
        1i32 << hits // 2^hits (Scheme A: 0->1x, 1->2x, 2->4x)
    }

    fn finish_self_draw_hu(&mut self, winner: usize, res: HuResult) {
        let (bird_seats, bird_values) = self.sample_two_birds(winner);
        let mut base_rewards = [0i32; NUM_PLAYERS];
        let mut eval_rewards = [0i32; NUM_PLAYERS];

        for loser in 0..NUM_PLAYERS {
            if loser == winner {
                continue;
            }
            let base = res.base_score;
            base_rewards[loser] -= base;
            base_rewards[winner] += base;

            let mult = Self::bird_multiplier(&bird_seats, winner, loser);
            let eval_pay = base * mult;
            eval_rewards[loser] -= eval_pay;
            eval_rewards[winner] += eval_pay;
        }

        let mut hu_results = [None; NUM_PLAYERS];
        hu_results[winner] = Some(res);

        self.outcome = RoundOutcome {
            is_draw: false,
            is_self_draw: true,
            winners: vec![winner],
            loser: None,
            hu_results,
            base_rewards,
            eval_rewards,
            bird_seats,
            bird_values,
        };
        self.phase = Phase::Terminal;
    }

    fn finish_discard_hu(
        &mut self,
        discarder: usize,
        winners: Vec<usize>,
        hu_results: [Option<HuResult>; NUM_PLAYERS],
    ) {
        let anchor = if winners.len() == 1 {
            winners[0]
        } else {
            discarder
        };
        let (bird_seats, bird_values) = self.sample_two_birds(anchor);
        let mut base_rewards = [0i32; NUM_PLAYERS];
        let mut eval_rewards = [0i32; NUM_PLAYERS];

        for &w in &winners {
            let base = hu_results[w].unwrap().base_score;
            base_rewards[discarder] -= base;
            base_rewards[w] += base;

            let mult = Self::bird_multiplier(&bird_seats, w, discarder);
            let eval_pay = base * mult;
            eval_rewards[discarder] -= eval_pay;
            eval_rewards[w] += eval_pay;
        }

        self.outcome = RoundOutcome {
            is_draw: false,
            is_self_draw: false,
            winners,
            loser: Some(discarder),
            hu_results,
            base_rewards,
            eval_rewards,
            bird_seats,
            bird_values,
        };
        self.phase = Phase::Terminal;
    }

    fn finish_draw(&mut self) {
        self.outcome = RoundOutcome {
            is_draw: true,
            ..RoundOutcome::default()
        };
        self.phase = Phase::Terminal;
    }

    /// Count total tiles currently accounted for across all zones (should always equal 108 before bird draw).
    pub fn total_tiles_accounted(&self) -> usize {
        let mut total = self.wall_rem();
        for p in 0..NUM_PLAYERS {
            total += self.hands[p].iter().map(|&c| c as usize).sum::<usize>();
            total += self.discards[p].len();
            for m in &self.melds[p] {
                total += match m.kind {
                    MeldKind::Chi | MeldKind::Pon => 3,
                    MeldKind::MingGang | MeldKind::AnGang | MeldKind::JiaGang => 4,
                };
            }
        }
        if matches!(self.phase, Phase::RespondKaiGangSelf { .. }) {
            total += 2;
        }
        total
    }
}

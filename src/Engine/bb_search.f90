module bb_search
    use iso_fortran_env, only: int8, int16, int32, int64, real32, real64
    use omp_lib, only: omp_get_thread_num
    use precomputed_attack_tables, only: WHITE, BLACK, N_ACTIONS, MAX_LEGAL, STATE_BYTES, init_attack_tables
    use bitboard_engine
    use bb_rng
    implicit none
    private

    public :: SelfPlayPool, MAX_LEAVES_PER_GAME
    public :: pool_create, pool_create_v2, pool_destroy
    public :: pool_set_v2_options, pool_set_eval_cache, pool_bump_eval_gen
    public :: pool_step_slot, pool_step_slot_nhwc, pool_accept_slot
    public :: pool_accept_and_step_slot, pool_accept_and_step_slot_nhwc
    public :: pool_finished_meta, pool_copy_finished, pool_copy_finished_v2

    integer(int32), parameter :: MAX_LEAVES_PER_GAME = 16
    integer(int32), parameter :: CACHE_MAX_NM = 64

    type :: CompactScratch
        integer(int32), allocatable :: remap(:)
        integer(int32), allocatable :: q(:)
        type(MCTSNode), allocatable :: tmp_nodes(:)
        type(MCTSEdge), allocatable :: tmp_edges(:)
    end type CompactScratch

    type :: EvalCacheEntry
        integer(int64) :: key = 0_int64
        integer(int32) :: gen = -1
        integer(int16) :: nm = 0_int16
        real(real32)   :: val = 0.0_real32
        integer(int16) :: priors(CACHE_MAX_NM) = 0_int16
    end type EvalCacheEntry

    type :: ThreadEvalCache
        integer(int32) :: mask = 0
        type(EvalCacheEntry), allocatable :: entries(:)
    end type ThreadEvalCache

    type :: MCTSNode
        integer(int32) :: first_edge = 0
        integer(int16) :: n_moves = 0_int16
        integer(int8)  :: expanded = 0_int8
        integer(int8)  :: has_terminal = 0_int8
        integer(int8)  :: pending = 0_int8
        real(real32)   :: v = 0.0_real32
        real(real32)   :: terminal_val = 0.0_real32
        integer(int32) :: total = 0
        integer(int32) :: in_flight_total = 0
    end type MCTSNode

    type :: MCTSEdge
        integer(int32) :: move = 0
        integer(int32) :: child = 0
        integer(int32) :: n = 0
        integer(int32) :: in_flight = 0
        real(real32)   :: w = 0.0_real32
        real(real32)   :: prior = 0.0_real32
        integer(int16) :: action_id = 0_int16
    end type MCTSEdge

    type :: FinishedGame
        integer(int32) :: n_rows = 0
        integer(int32) :: width = 0
        integer(int32) :: capped = 0
        integer(int8),  allocatable :: states(:, :)
        integer(int16), allocatable :: ids(:, :)
        integer(int16), allocatable :: visits(:, :)
        real(real32),   allocatable :: wdl(:, :)
        real(real32),   allocatable :: q_root(:)
        integer(int16), allocatable :: moves_left(:)
        integer(int8),  allocatable :: flags(:)
    end type FinishedGame

    type :: GameState
        type(Board) :: b
        integer(int64) :: rng(4) = 0_int64
        integer(int32) :: budget = 128
        integer(int32) :: fast_visits = 128
        real(real32)   :: full_prob = 1.0_real32
        real(real32)   :: forced_k = 0.0_real32
        integer(int32) :: leaves_per_game = 1
        logical        :: is_full_search = .true.
        integer(int32) :: target_budget = 128
        integer(int32) :: cap = 192
        integer(int32) :: root = 1
        logical        :: need_noise = .true.
        integer(int32) :: searched = 0

        type(MCTSNode), allocatable :: nodes(:)
        type(MCTSEdge), allocatable :: edges(:)
        integer(int32) :: node_cap = 0
        integer(int32) :: edge_cap = 0
        integer(int32) :: node_used = 0
        integer(int32) :: edge_used = 0

        integer(int32) :: path_node(MAX_HIST) = 0
        integer(int32) :: path_edge(MAX_HIST) = 0
        integer(int32) :: path_len = 0

        integer(int32) :: pending_count = 0
        integer(int32) :: pending_node(MAX_LEAVES_PER_GAME) = 0
        integer(int32) :: pending_nm(MAX_LEAVES_PER_GAME) = 0
        integer(int8)  :: pending_valid(MAX_LEAVES_PER_GAME) = 0_int8
        integer(int64) :: pending_key(MAX_LEAVES_PER_GAME) = 0_int64
        integer(int32) :: pending_moves(MAX_LEGAL, MAX_LEAVES_PER_GAME) = 0
        integer(int16) :: pending_ids(MAX_LEGAL, MAX_LEAVES_PER_GAME) = 0_int16
        integer(int32) :: pending_path_len(MAX_LEAVES_PER_GAME) = 0
        integer(int32), allocatable :: pending_path_node(:, :)
        integer(int32), allocatable :: pending_path_edge(:, :)

        ! Optional v2 self-play speedups (all disabled by default in pool_create)
        logical        :: single_move_skip = .false.
        logical        :: fast_early_stop = .false.
        real(real32)   :: resign_threshold = -2.0_real32
        integer(int32) :: resign_plies = 4
        real(real32)   :: resign_disable_prob = 0.15_real32
        integer(int32) :: draw_adj_ply = 0
        integer(int32) :: draw_adj_halfmove = 30
        real(real32)   :: draw_adj_threshold = 0.03_real32
        integer(int32) :: draw_adj_plies = 10
        logical        :: adj_disabled = .false.
        integer(int32) :: resign_streak = 0
        integer(int32) :: resign_side = -1
        integer(int32) :: draw_streak = 0

        integer(int32) :: n_rows = 0
        integer(int8),  allocatable :: row_states(:, :)
        integer(int16), allocatable :: row_ids(:, :)
        integer(int16), allocatable :: row_visits(:, :)
        integer(int16), allocatable :: row_n_moves(:)
        integer(int8),  allocatable :: row_turn(:)
        real(real32),   allocatable :: row_q_root(:)
        integer(int8),  allocatable :: row_flags(:)

        logical :: has_finished = .false.
        type(FinishedGame) :: fin
    end type GameState

    type :: SlotState
        type(GameState), allocatable :: games(:)
        type(FinishedGame), allocatable :: finished(:)
        integer(int32) :: n_finished = 0
    end type SlotState

    type :: SelfPlayPool
        integer(int32) :: n_slots = 0
        integer(int32) :: games_per_slot = 0
        integer(int32) :: visits = 128
        integer(int32) :: fast_visits = 128
        real(real32)   :: full_prob = 1.0_real32
        real(real32)   :: forced_k = 0.0_real32
        integer(int32) :: leaves_per_game = 1
        integer(int32) :: plies = 192
        integer(int32) :: n_threads = 1
        logical        :: cache_enabled = .false.
        integer(int32) :: eval_gen = 1
        type(SlotState), allocatable :: slots(:)
        type(CompactScratch), allocatable :: scratch(:)
        type(ThreadEvalCache), allocatable :: t_cache(:)
    end type SelfPlayPool

contains

    ! --- Dirichlet noise (uses bb_rng compiled with -fwrapv) ---

    subroutine add_dirichlet_noise(g, fe, nm)
        type(GameState), intent(inout) :: g
        integer(int32), intent(in) :: fe, nm
        real(real64) :: d(MAX_LEGAL), total, inv
        integer(int32) :: k

        if (nm <= 1) return
        total = 0.0_real64
        do k = 1, nm
            d(k) = rng_gamma_03(g%rng)
            total = total + d(k)
        end do
        if (total > 1.0e-30_real64) then
            inv = 1.0_real64 / total
            do k = 1, nm
                g%edges(fe + k - 1)%prior = 0.75_real32 * g%edges(fe + k - 1)%prior + &
                                           0.25_real32 * real(d(k) * inv, real32)
            end do
        else
            inv = 1.0_real64 / real(nm, real64)
            do k = 1, nm
                g%edges(fe + k - 1)%prior = 0.75_real32 * g%edges(fe + k - 1)%prior + &
                                           0.25_real32 * real(inv, real32)
            end do
        end if
    end subroutine add_dirichlet_noise

    ! --- Tree arena management ---

    subroutine start_new_root_search(g)
        type(GameState), intent(inout) :: g

        if (g%full_prob >= 1.0_real32) then
            g%is_full_search = .true.
            g%target_budget = g%budget
        else if (g%full_prob <= 0.0_real32) then
            g%is_full_search = .false.
            g%target_budget = g%fast_visits
        else
            g%is_full_search = (real(rng_u01(g%rng), real32) < g%full_prob)
            if (g%is_full_search) then
                g%target_budget = g%budget
            else
                g%target_budget = g%fast_visits
            end if
        end if
        g%need_noise = g%is_full_search
    end subroutine start_new_root_search

    subroutine init_game(g, visits, fast_visits, full_prob, forced_k, leaves_per_game, cap, seed)
        type(GameState), intent(inout) :: g
        integer(int32), intent(in) :: visits, fast_visits, leaves_per_game, cap
        real(real32), intent(in) :: full_prob, forced_k
        integer(int64), intent(in) :: seed
        integer(int64) :: sm
        integer(int32) :: k, n_open, moves(MAX_LEGAL), n_moves, occ
        logical :: is_term
        real :: t_val

        sm = seed
        do k = 1, 4
            g%rng(k) = splitmix64(sm)
        end do
        g%budget = visits
        g%fast_visits = fast_visits
        g%full_prob = full_prob
        g%forced_k = forced_k
        g%leaves_per_game = leaves_per_game
        g%cap = cap

        if (.not. allocated(g%nodes)) then
            g%node_cap = max(512, 3 * visits + 128 + leaves_per_game * 4)
            g%edge_cap = g%node_cap * 36
            allocate(g%nodes(g%node_cap))
            allocate(g%edges(g%edge_cap))
            allocate(g%pending_path_node(MAX_HIST, leaves_per_game))
            allocate(g%pending_path_edge(MAX_HIST, leaves_per_game))
            allocate(g%row_states(STATE_BYTES, cap))
            allocate(g%row_ids(MAX_LEGAL, cap))
            allocate(g%row_visits(MAX_LEGAL, cap))
            allocate(g%row_n_moves(cap))
            allocate(g%row_turn(cap))
            allocate(g%row_q_root(cap))
            allocate(g%row_flags(cap))
        end if

        call reset_game(g)
        g%has_finished = .false.
        n_open = rng_int(g%rng, 9)
        do k = 1, n_open
            call generate_legal_moves(g%b, moves, n_moves)
            occ = count_occurrences(g%b)
            call terminal_value(g%b, occ, n_moves, is_term, t_val)
            if (is_term) exit
            call make_move(g%b, moves(rng_int(g%rng, n_moves) + 1))
        end do
    end subroutine init_game

    subroutine reset_game(g)
        type(GameState), intent(inout) :: g

        call board_init_startpos(g%b)
        g%node_used = 1
        g%edge_used = 0
        g%root = 1
        g%nodes(1) = MCTSNode()
        g%searched = 0
        g%path_len = 0
        g%pending_count = 0
        g%pending_node = 0
        g%pending_nm = 0
        g%pending_valid = 0_int8
        g%pending_key = 0_int64
        g%pending_path_len = 0
        g%n_rows = 0
        g%resign_streak = 0
        g%resign_side = -1
        g%draw_streak = 0
        g%adj_disabled = (g%resign_disable_prob > 0.0_real32) .and. &
                         (real(rng_u01(g%rng), real32) < g%resign_disable_prob)
        call start_new_root_search(g)
    end subroutine reset_game

    subroutine reinit_game_with_existing_rng(g)
        type(GameState), intent(inout) :: g
        integer(int32) :: k, n_open, moves(MAX_LEGAL), n_moves, occ
        logical :: is_term
        real :: t_val

        call reset_game(g)
        n_open = rng_int(g%rng, 9)
        do k = 1, n_open
            call generate_legal_moves(g%b, moves, n_moves)
            occ = count_occurrences(g%b)
            call terminal_value(g%b, occ, n_moves, is_term, t_val)
            if (is_term) exit
            call make_move(g%b, moves(rng_int(g%rng, n_moves) + 1))
        end do
    end subroutine reinit_game_with_existing_rng

    subroutine grow_nodes(g)
        type(GameState), intent(inout) :: g
        type(MCTSNode), allocatable :: tmp(:)
        integer(int32) :: new_cap

        new_cap = g%node_cap * 2
        allocate(tmp(new_cap))
        tmp(1:g%node_used) = g%nodes(1:g%node_used)
        call move_alloc(tmp, g%nodes)
        g%node_cap = new_cap
    end subroutine grow_nodes

    subroutine grow_edges(g, min_needed)
        type(GameState), intent(inout) :: g
        integer(int32), intent(in) :: min_needed
        type(MCTSEdge), allocatable :: tmp(:)
        integer(int32) :: new_cap

        new_cap = max(g%edge_cap * 2, g%edge_used + min_needed + 1024)
        allocate(tmp(new_cap))
        tmp(1:g%edge_used) = g%edges(1:g%edge_used)
        call move_alloc(tmp, g%edges)
        g%edge_cap = new_cap
    end subroutine grow_edges

    integer(int32) function alloc_node(g)
        type(GameState), intent(inout) :: g
        if (g%node_used >= g%node_cap) call grow_nodes(g)
        g%node_used = g%node_used + 1
        g%nodes(g%node_used) = MCTSNode()
        alloc_node = g%node_used
    end function alloc_node

    subroutine compact_tree(g, sc)
        type(GameState), intent(inout) :: g
        type(CompactScratch), intent(inout) :: sc
        integer(int32) :: head, new_n, new_e, old_u, old_fe, nm, k, old_c, need_n, need_e

        need_n = max(1, g%node_used)
        need_e = max(1, g%edge_used)
        if (.not. allocated(sc%remap)) then
            allocate(sc%remap(max(need_n, g%node_cap)))
            allocate(sc%q(max(need_n, g%node_cap)))
            allocate(sc%tmp_nodes(max(need_n, g%node_cap)))
        else if (size(sc%remap) < need_n) then
            deallocate(sc%remap, sc%q, sc%tmp_nodes)
            allocate(sc%remap(max(need_n * 2, g%node_cap)))
            allocate(sc%q(max(need_n * 2, g%node_cap)))
            allocate(sc%tmp_nodes(max(need_n * 2, g%node_cap)))
        end if
        if (.not. allocated(sc%tmp_edges)) then
            allocate(sc%tmp_edges(max(need_e, g%edge_cap)))
        else if (size(sc%tmp_edges) < need_e) then
            deallocate(sc%tmp_edges)
            allocate(sc%tmp_edges(max(need_e * 2, g%edge_cap)))
        end if

        sc%remap(1:g%node_used) = 0

        new_n = 1
        new_e = 0
        sc%q(1) = g%root
        sc%remap(g%root) = 1
        head = 1

        do while (head <= new_n)
            old_u = sc%q(head)
            sc%tmp_nodes(head) = g%nodes(old_u)
            sc%tmp_nodes(head)%in_flight_total = 0
            sc%tmp_nodes(head)%pending = 0_int8
            if (sc%tmp_nodes(head)%expanded == 1_int8) then
                old_fe = g%nodes(old_u)%first_edge
                nm = int(g%nodes(old_u)%n_moves, int32)
                sc%tmp_nodes(head)%first_edge = new_e + 1
                do k = 1, nm
                    sc%tmp_edges(new_e + k) = g%edges(old_fe + k - 1)
                    sc%tmp_edges(new_e + k)%in_flight = 0
                    old_c = sc%tmp_edges(new_e + k)%child
                    if (old_c > 0) then
                        if (sc%remap(old_c) == 0) then
                            new_n = new_n + 1
                            sc%remap(old_c) = new_n
                            sc%q(new_n) = old_c
                        end if
                        sc%tmp_edges(new_e + k)%child = sc%remap(old_c)
                    end if
                end do
                new_e = new_e + nm
            end if
            head = head + 1
        end do

        g%nodes(1:new_n) = sc%tmp_nodes(1:new_n)
        if (new_e > 0) g%edges(1:new_e) = sc%tmp_edges(1:new_e)
        g%root = 1
        g%node_used = new_n
        g%edge_used = new_e
    end subroutine compact_tree

    ! --- Helper for finished game zero-copy move ---

    subroutine move_finished(src, dst)
        type(FinishedGame), intent(inout) :: src, dst
        dst%n_rows = src%n_rows
        dst%width = src%width
        dst%capped = src%capped
        call move_alloc(src%states, dst%states)
        call move_alloc(src%ids, dst%ids)
        call move_alloc(src%visits, dst%visits)
        call move_alloc(src%wdl, dst%wdl)
        call move_alloc(src%q_root, dst%q_root)
        call move_alloc(src%moves_left, dst%moves_left)
        call move_alloc(src%flags, dst%flags)
    end subroutine move_finished

    ! --- Eval cache helpers ---

    pure integer(int64) function eval_cache_key(b, occ)
        type(Board), intent(in) :: b
        integer(int32), intent(in) :: occ
        integer(int64) :: k
        k = ieor(pos_key(b), ieor(ishft(int(occ, int64), 56), ishft(int(min(15, b%halfmove / 8), int64), 48)))
        if (k == 0_int64) k = 1_int64
        eval_cache_key = k
    end function eval_cache_key

    ! --- Search operations ---

    logical function root_search_done(g)
        type(GameState), intent(in) :: g
        integer(int32) :: root, fe, nm, tot, k, en, top1_n, top2_n, top1_k, rem
        real(real32) :: top1_q

        root = g%root
        if (g%nodes(root)%expanded == 0_int8) then
            root_search_done = .false.
            return
        end if
        tot = g%nodes(root)%total
        if (tot >= g%target_budget) then
            root_search_done = .true.
            return
        end if
        nm = int(g%nodes(root)%n_moves, int32)
        if (g%single_move_skip .and. nm == 1 .and. tot >= 1) then
            root_search_done = .true.
            return
        end if
        if (g%fast_early_stop .and. (.not. g%is_full_search) .and. nm > 1 .and. &
            g%n_rows + 1 > 24 .and. tot >= 8) then
            fe = g%nodes(root)%first_edge
            top1_n = -1
            top2_n = -1
            top1_k = 0
            do k = 0, nm - 1
                en = g%edges(fe + k)%n
                if (en > top1_n) then
                    top2_n = top1_n
                    top1_n = en
                    top1_k = k
                else if (en > top2_n) then
                    top2_n = en
                end if
            end do
            rem = g%target_budget - tot
            if (top1_n > top2_n + rem) then
                root_search_done = .true.
                return
            end if
            if (top1_n >= 4) then
                top1_q = g%edges(fe + top1_k)%w / real(top1_n, real32)
                if (top1_q >= 0.999_real32) then
                    root_search_done = .true.
                    return
                end if
            end if
        end if
        root_search_done = .false.
    end function root_search_done

    integer(int32) function select_edge(g, node, is_root, blocked)
        type(GameState), intent(in) :: g
        integer(int32), intent(in) :: node
        logical, intent(in) :: is_root
        integer(int64), intent(in), optional :: blocked(4)

        integer(int32) :: fe, nm, k, e_idx, en, inf, n_eff, tot_eff, best_k, child
        integer(int32) :: best_forced_k, n_forced, deficit, best_deficit
        real(real32) :: fpu, c_puct, q, score, best_score, target_sq, ne_p1, forced_base
        logical :: use_forced, has_blocked

        fe = g%nodes(node)%first_edge
        nm = int(g%nodes(node)%n_moves, int32)
        tot_eff = g%nodes(node)%total + g%nodes(node)%in_flight_total
        use_forced = is_root .and. g%is_full_search .and. (g%forced_k > 0.0_real32)
        has_blocked = present(blocked)

        ! KataGo forced playouts at root on full searches (avoid sqrt unless deficit exists)
        if (use_forced) then
            forced_base = g%forced_k * real(max(1, tot_eff), real32)
            best_forced_k = -1
            best_deficit = 0
            do k = 0, nm - 1
                if (has_blocked) then
                    if (btest(blocked(ishft(k, -6) + 1), iand(k, 63))) cycle
                end if
                e_idx = fe + k
                inf = g%edges(e_idx)%in_flight
                if (inf > 0) then
                    child = g%edges(e_idx)%child
                    if (child > 0) then
                        if (g%nodes(child)%expanded == 0_int8 .and. g%nodes(child)%pending /= 0_int8) cycle
                    end if
                end if
                en = g%edges(e_idx)%n
                if (en > 0) then
                    n_eff = en + inf
                    target_sq = forced_base * g%edges(e_idx)%prior
                    ne_p1 = real(n_eff + 1, real32)
                    if (ne_p1 * ne_p1 <= target_sq) then
                        n_forced = int(sqrt(target_sq), int32)
                        deficit = n_forced - n_eff
                        if (deficit > best_deficit) then
                            best_deficit = deficit
                            best_forced_k = k
                        end if
                    end if
                end if
            end do
            if (best_forced_k >= 0) then
                select_edge = best_forced_k
                return
            end if
        end if

        ! LC0 unscored virtual visits + collision avoidance
        ! Because each non-root node has a unique parent edge, pending==1 implies in_flight>0;
        ! checking inf>0 first avoids >95% of random pointer-chasing loads into g%nodes(child).
        fpu = g%nodes(node)%v - 0.2_real32
        c_puct = 1.5_real32 * sqrt(real(1 + tot_eff, real32))
        best_k = -1
        best_score = -1.0e30_real32
        do k = 0, nm - 1
            if (has_blocked) then
                if (btest(blocked(ishft(k, -6) + 1), iand(k, 63))) cycle
            end if
            e_idx = fe + k
            inf = g%edges(e_idx)%in_flight
            if (inf > 0) then
                child = g%edges(e_idx)%child
                if (child > 0) then
                    if (g%nodes(child)%expanded == 0_int8 .and. g%nodes(child)%pending /= 0_int8) cycle
                end if
            end if
            en = g%edges(e_idx)%n
            n_eff = en + inf
            if (en > 0) then
                q = g%edges(e_idx)%w / real(en, real32)
            else
                q = fpu
            end if
            score = q + c_puct * g%edges(e_idx)%prior / real(1 + n_eff, real32)
            if (best_k < 0 .or. score > best_score) then
                best_score = score
                best_k = k
            end if
        end do
        select_edge = best_k
    end function select_edge

    subroutine backup_path(g, value_in)
        type(GameState), intent(inout) :: g
        real(real32), intent(in) :: value_in
        integer(int32) :: i, parent, e_idx
        real(real32) :: val

        val = value_in
        do i = g%path_len, 1, -1
            call unmake_move(g%b)
            val = -val
            parent = g%path_node(i)
            e_idx = g%path_edge(i)
            g%edges(e_idx)%n = g%edges(e_idx)%n + 1
            g%edges(e_idx)%w = g%edges(e_idx)%w + val
            g%nodes(parent)%total = g%nodes(parent)%total + 1
        end do
        g%path_len = 0
    end subroutine backup_path

    subroutine unwind_path(g)
        type(GameState), intent(inout) :: g
        integer(int32) :: i

        do i = g%path_len, 1, -1
            call unmake_move(g%b)
        end do
        g%path_len = 0
    end subroutine unwind_path

    recursive logical function descend_to_leaf(g, node, is_root, leaf_node) result(ok)
        type(GameState), intent(inout) :: g
        integer(int32), intent(in) :: node
        logical, intent(in) :: is_root
        integer(int32), intent(out) :: leaf_node

        integer(int32) :: best_k, fe, e_idx, child
        integer(int64) :: blocked(4)

        ok = .false.
        leaf_node = 0

        if (g%nodes(node)%expanded == 0_int8) then
            if (g%nodes(node)%pending /= 0_int8) then
                return
            end if
            leaf_node = node
            ok = .true.
            return
        end if

        if (g%path_len >= MAX_HIST .or. g%b%ply >= MAX_HIST) then
            return
        end if

        blocked = 0_int64
        fe = g%nodes(node)%first_edge
        do
            best_k = select_edge(g, node, is_root, blocked)
            if (best_k < 0) return

            e_idx = fe + best_k
            child = g%edges(e_idx)%child
            if (child == 0) then
                child = alloc_node(g)
                g%edges(e_idx)%child = child
            end if

            g%path_len = g%path_len + 1
            g%path_node(g%path_len) = node
            g%path_edge(g%path_len) = e_idx
            call make_move(g%b, g%edges(e_idx)%move)

            if (descend_to_leaf(g, child, .false., leaf_node)) then
                ok = .true.
                return
            end if

            ! Selected child subtree is completely blocked; backtrack and mark edge
            call unmake_move(g%b)
            g%path_len = g%path_len - 1
            blocked(ishft(best_k, -6) + 1) = ibset(blocked(ishft(best_k, -6) + 1), iand(best_k, 63))
        end do
    end function descend_to_leaf

    subroutine finish_game(g, val_in, capped, adjudicated)
        type(GameState), intent(inout) :: g
        real(real32), intent(in) :: val_in
        logical, intent(in) :: capped
        logical, intent(in), optional :: adjudicated
        integer(int32) :: n_rows, width, j, nm, final_turn
        real(real32) :: val, v, uncertain
        logical :: is_adj

        is_adj = .false.
        if (present(adjudicated)) is_adj = adjudicated

        if (g%n_rows <= 0) then
            ! Do NOT clear g%has_finished: preserve a previously completed game if a 0-row
            ! terminal opening occurs after reinitialization.
            return
        end if

        val = max(-1.0_real32, min(1.0_real32, val_in))
        final_turn = g%b%turn
        n_rows = g%n_rows
        width = 1
        do j = 1, n_rows
            nm = int(g%row_n_moves(j), int32)
            if (nm > width) width = nm
        end do

        g%fin%n_rows = n_rows
        g%fin%width = width
        if (capped) then
            g%fin%capped = 1
        else
            g%fin%capped = 0
        end if

        if (allocated(g%fin%states)) deallocate(g%fin%states)
        if (allocated(g%fin%ids)) deallocate(g%fin%ids)
        if (allocated(g%fin%visits)) deallocate(g%fin%visits)
        if (allocated(g%fin%wdl)) deallocate(g%fin%wdl)
        if (allocated(g%fin%q_root)) deallocate(g%fin%q_root)
        if (allocated(g%fin%moves_left)) deallocate(g%fin%moves_left)
        if (allocated(g%fin%flags)) deallocate(g%fin%flags)

        allocate(g%fin%states(STATE_BYTES, n_rows))
        allocate(g%fin%ids(width, n_rows))
        allocate(g%fin%visits(width, n_rows))
        allocate(g%fin%wdl(3, n_rows))
        allocate(g%fin%q_root(n_rows))
        allocate(g%fin%moves_left(n_rows))
        allocate(g%fin%flags(n_rows))

        g%fin%ids = int(N_ACTIONS, int16)
        g%fin%visits = 0_int16

        do j = 1, n_rows
            nm = int(g%row_n_moves(j), int32)
            g%fin%states(:, j) = g%row_states(:, j)
            g%fin%ids(1:nm, j) = g%row_ids(1:nm, j)
            g%fin%visits(1:nm, j) = g%row_visits(1:nm, j)
            g%fin%q_root(j) = g%row_q_root(j)

            if (int(g%row_turn(j), int32) == final_turn) then
                v = val
            else
                v = -val
            end if

            if (capped) then
                uncertain = (1.0_real32 - abs(v)) / 3.0_real32
                g%fin%wdl(1, j) = max(v, 0.0_real32) + uncertain
                g%fin%wdl(2, j) = uncertain
                g%fin%wdl(3, j) = max(-v, 0.0_real32) + uncertain
                g%fin%moves_left(j) = 0_int16
                g%fin%flags(j) = g%row_flags(j)
            else
                g%fin%wdl(1, j) = max(v, 0.0_real32)
                g%fin%wdl(2, j) = 1.0_real32 - abs(v)
                g%fin%wdl(3, j) = max(-v, 0.0_real32)
                if (is_adj) then
                    ! Keep mlh_mask=0 on adjudicated games so MLH trains only on true terminal lengths.
                    g%fin%moves_left(j) = 0_int16
                    g%fin%flags(j) = g%row_flags(j)
                else
                    g%fin%moves_left(j) = int(n_rows - j, int16)
                    g%fin%flags(j) = ior(g%row_flags(j), 2_int8)
                end if
            end if
        end do

        g%has_finished = .true.
    end subroutine finish_game

    subroutine record_root_row_and_advance(g, sc, finished_game)
        type(GameState), intent(inout) :: g
        type(CompactScratch), intent(inout) :: sc
        logical, intent(out) :: finished_game

        integer(int32) :: root, fe, nm, r, k, best_k, best_n, tot, tot_eff, pick, cum, occ
        integer(int32) :: child, en, n_forced, p_n
        integer(int32) :: pruned_vis(MAX_LEGAL)
        real(real32) :: w_sum, q_root, fpu, c_puct, best_q, best_score, q, score

        finished_game = .false.
        root = g%root
        fe = g%nodes(root)%first_edge
        nm = int(g%nodes(root)%n_moves, int32)
        tot = g%nodes(root)%total

        w_sum = 0.0_real32
        do k = 0, nm - 1
            w_sum = w_sum + g%edges(fe + k)%w
        end do
        q_root = w_sum / real(max(1, tot), real32)

        if (g%n_rows >= g%cap .or. g%b%ply >= MAX_HIST) then
            call finish_game(g, q_root, .true.)
            finished_game = .true.
            return
        end if

        ! Optional resignation adjudication (disabled on resign_disable_prob fraction of games)
        if ((.not. g%adj_disabled) .and. g%resign_threshold > -1.5_real32 .and. g%n_rows >= 30) then
            if (q_root <= g%resign_threshold) then
                if (g%resign_side == g%b%turn) then
                    g%resign_streak = g%resign_streak + 1
                else
                    g%resign_side = g%b%turn
                    g%resign_streak = 1
                end if
            else if (q_root >= -g%resign_threshold) then
                if (g%resign_side == (1 - g%b%turn)) then
                    g%resign_streak = g%resign_streak + 1
                else
                    g%resign_side = 1 - g%b%turn
                    g%resign_streak = 1
                end if
            else
                g%resign_side = -1
                g%resign_streak = 0
            end if
            if (g%resign_streak >= g%resign_plies) then
                if (g%b%turn == g%resign_side) then
                    call finish_game(g, -1.0_real32, .false., adjudicated=.true.)
                else
                    call finish_game(g, 1.0_real32, .false., adjudicated=.true.)
                end if
                finished_game = .true.
                return
            end if
        end if

        ! Optional draw adjudication for dead-drawn quiet endgames
        if ((.not. g%adj_disabled) .and. g%draw_adj_ply > 0 .and. g%n_rows >= g%draw_adj_ply .and. &
            g%b%halfmove >= g%draw_adj_halfmove .and. abs(q_root) <= g%draw_adj_threshold) then
            g%draw_streak = g%draw_streak + 1
            if (g%draw_streak >= g%draw_adj_plies) then
                call finish_game(g, 0.0_real32, .false., adjudicated=.true.)
                finished_game = .true.
                return
            end if
        else
            g%draw_streak = 0
        end if

        ! Pick move using unpruned visits
        if (g%n_rows + 1 <= 24) then
            pick = rng_int(g%rng, max(1, tot))
            cum = 0
            best_k = nm - 1
            do k = 0, nm - 1
                cum = cum + g%edges(fe + k)%n
                if (pick < cum) then
                    best_k = k
                    exit
                end if
            end do
        else
            best_k = 0
            best_n = g%edges(fe)%n
            do k = 1, nm - 1
                if (g%edges(fe + k)%n > best_n) then
                    best_n = g%edges(fe + k)%n
                    best_k = k
                end if
            end do
        end if

        ! Compute policy target visits (with KataGo forced-playout pruning on full search)
        do k = 0, nm - 1
            pruned_vis(k + 1) = g%edges(fe + k)%n
        end do
        if (g%is_full_search .and. g%forced_k > 0.0_real32 .and. nm > 1) then
            block
                integer(int32) :: argmax_k, argmax_n
                argmax_k = 0
                argmax_n = g%edges(fe)%n
                do k = 1, nm - 1
                    if (g%edges(fe + k)%n > argmax_n) then
                        argmax_n = g%edges(fe + k)%n
                        argmax_k = k
                    end if
                end do
                fpu = g%nodes(root)%v - 0.2_real32
                tot_eff = max(1, tot)
                c_puct = 1.5_real32 * sqrt(real(1 + tot_eff, real32))
                if (argmax_n > 0) then
                    best_q = g%edges(fe + argmax_k)%w / real(argmax_n, real32)
                else
                    best_q = fpu
                end if
                best_score = best_q + c_puct * g%edges(fe + argmax_k)%prior / real(1 + argmax_n, real32)
                do k = 0, nm - 1
                    if (k == argmax_k) cycle
                    en = g%edges(fe + k)%n
                    if (en <= 0) cycle
                    n_forced = int(sqrt(g%forced_k * g%edges(fe + k)%prior * real(tot_eff, real32)), int32)
                    if (n_forced <= 0) cycle
                    q = g%edges(fe + k)%w / real(en, real32)
                    p_n = en
                    do while (p_n > max(0, en - n_forced) .and. p_n > 0)
                        score = q + c_puct * g%edges(fe + k)%prior / real(p_n, real32)
                        if (score < best_score) then
                            p_n = p_n - 1
                        else
                            exit
                        end if
                    end do
                    if (p_n == 1 .and. argmax_n >= 4) p_n = 0
                    pruned_vis(k + 1) = p_n
                end do
            end block
        end if

        r = g%n_rows + 1
        g%n_rows = r
        occ = count_occurrences(g%b)
        call encode_board(g%b, occ, g%row_states(:, r))
        g%row_n_moves(r) = int(nm, int16)
        g%row_turn(r) = int(g%b%turn, int8)
        g%row_q_root(r) = q_root
        if (g%is_full_search) then
            g%row_flags(r) = 1_int8
        else
            g%row_flags(r) = 0_int8
        end if
        do k = 0, nm - 1
            g%row_ids(k + 1, r) = g%edges(fe + k)%action_id
            g%row_visits(k + 1, r) = int(pruned_vis(k + 1), int16)
        end do

        call make_move(g%b, g%edges(fe + best_k)%move)
        child = g%edges(fe + best_k)%child
        if (child == 0) child = alloc_node(g)
        g%root = child
        call start_new_root_search(g)

        if (g%node_used > (g%node_cap * 3) / 4 .or. g%edge_used > (g%edge_cap * 3) / 4) then
            call compact_tree(g, sc)
        end if
    end subroutine record_root_row_and_advance

    ! Requests 1..lpg leaf evaluations for a single game.
    ! Returns .true. if at least 1 valid leaf was queued (remaining columns padded with duplicates
    ! marked pending_valid=0). Returns .false. if the game finished and must be reinitialized.
    logical function request_leaves(g, lpg, sc, cache_enabled, eval_gen, tc, states_out, ids_out, max_nm_out)
        type(GameState), intent(inout) :: g
        integer(int32), intent(in) :: lpg, eval_gen
        type(CompactScratch), intent(inout) :: sc
        logical, intent(in) :: cache_enabled
        type(ThreadEvalCache), intent(inout), optional :: tc
        integer(int8), intent(out) :: states_out(STATE_BYTES, lpg)
        integer(int16), intent(out) :: ids_out(MAX_LEGAL, lpg)
        integer(int32), intent(out) :: max_nm_out

        integer(int32) :: root, node, occ, m, i, parent, e_idx, best_k, child, slot, fe, k
        integer(int32) :: moves(MAX_LEGAL), n_moves
        integer(int16) :: tmp_ids(CACHE_MAX_NM)
        integer(int64) :: ck
        real(real32)   :: p_sum, p_inv
        logical :: is_term, finished_game, found, use_cache
        real :: t_val

        request_leaves = .false.
        max_nm_out = 0
        g%pending_count = 0
        g%pending_valid = 0_int8
        use_cache = cache_enabled .and. present(tc)

        do
            root = g%root
            if (g%nodes(root)%expanded == 1_int8 .and. g%need_noise) then
                call add_dirichlet_noise(g, g%nodes(root)%first_edge, int(g%nodes(root)%n_moves, int32))
                g%need_noise = .false.
            end if

            if (g%pending_count == 0 .and. root_search_done(g)) then
                call record_root_row_and_advance(g, sc, finished_game)
                if (finished_game) return
                cycle
            end if

            ! Stop collecting more unique leaves once we hit target budget or lpg
            if (g%pending_count >= lpg) exit
            if (g%pending_count > 0 .and. g%nodes(root)%expanded == 1_int8 .and. &
                (g%nodes(root)%total + g%nodes(root)%in_flight_total) >= g%target_budget) then
                exit
            end if

            g%path_len = 0
            if (g%pending_count == 0) then
                ! Fast non-recursive descent when no leaves are pending yet
                node = root
                found = .true.
                do while (g%nodes(node)%expanded == 1_int8)
                    if (g%path_len >= MAX_HIST .or. g%b%ply >= MAX_HIST) then
                        found = .false.
                        exit
                    end if
                    best_k = select_edge(g, node, node == root)
                    if (best_k < 0) then
                        found = .false.
                        exit
                    end if
                    e_idx = g%nodes(node)%first_edge + best_k
                    g%path_len = g%path_len + 1
                    g%path_node(g%path_len) = node
                    g%path_edge(g%path_len) = e_idx
                    call make_move(g%b, g%edges(e_idx)%move)
                    child = g%edges(e_idx)%child
                    if (child == 0) then
                        child = alloc_node(g)
                        g%edges(e_idx)%child = child
                    end if
                    node = child
                end do
            else
                ! Collision-avoiding recursive descent with backtracking over blocked subtrees
                found = descend_to_leaf(g, root, .true., node)
            end if

            if (.not. found) then
                call unwind_path(g)
                if (g%pending_count == 0) then
                    ! Safety net if MAX_HIST reached with nothing pending
                    call finish_game(g, 0.0_real32, .true.)
                    return
                end if
                exit
            end if

            if (g%nodes(node)%has_terminal == 0_int8) then
                call generate_legal_moves(g%b, moves, n_moves)
                occ = count_occurrences(g%b)
                call terminal_value(g%b, occ, n_moves, is_term, t_val)
                if (.not. is_term) then
                    ck = 0_int64
                    if (use_cache .and. n_moves <= CACHE_MAX_NM) then
                        ck = eval_cache_key(g%b, occ)
                        if (g%path_len > 0) then
                            slot = int(iand(ieor(ck, ishft(ck, -32)), int(tc%mask, int64)), int32) + 1
                            if (tc%entries(slot)%gen == eval_gen .and. &
                                tc%entries(slot)%key == ck .and. &
                                int(tc%entries(slot)%nm, int32) == n_moves) then
                                ! Direct cache hit: expand & back up without queueing a TPU eval
                                if (g%edge_used + n_moves > g%edge_cap) call grow_edges(g, n_moves)
                                fe = g%edge_used + 1
                                g%edge_used = g%edge_used + n_moves
                                g%nodes(node)%first_edge = fe
                                g%nodes(node)%n_moves = int(n_moves, int16)
                                g%nodes(node)%expanded = 1_int8
                                g%nodes(node)%v = tc%entries(slot)%val
                                call fill_move_ids(g%b, moves, n_moves, tmp_ids)
                                p_sum = 0.0_real32
                                do k = 1, n_moves
                                    p_sum = p_sum + real(tc%entries(slot)%priors(k), real32)
                                end do
                                if (p_sum > 0.0_real32) then
                                    p_inv = 1.0_real32 / p_sum
                                else
                                    p_inv = 0.0_real32
                                end if
                                do k = 0, n_moves - 1
                                    g%edges(fe + k)%move = moves(k + 1)
                                    g%edges(fe + k)%action_id = tmp_ids(k + 1)
                                    g%edges(fe + k)%child = 0
                                    g%edges(fe + k)%n = 0
                                    g%edges(fe + k)%in_flight = 0
                                    g%edges(fe + k)%w = 0.0_real32
                                    if (p_inv > 0.0_real32) then
                                        g%edges(fe + k)%prior = real(tc%entries(slot)%priors(k + 1), real32) * p_inv
                                    else
                                        g%edges(fe + k)%prior = 1.0_real32 / real(n_moves, real32)
                                    end if
                                end do
                                g%searched = g%searched + 1
                                call backup_path(g, tc%entries(slot)%val)
                                cycle
                            end if
                        end if
                    end if

                    m = g%pending_count + 1
                    call encode_board(g%b, occ, states_out(:, m))
                    call fill_move_ids(g%b, moves, n_moves, ids_out(:, m))
                    if (n_moves < MAX_LEGAL) ids_out(n_moves + 1:MAX_LEGAL, m) = int(N_ACTIONS, int16)

                    g%pending_count = m
                    g%pending_valid(m) = 1_int8
                    g%pending_node(m) = node
                    g%pending_nm(m) = n_moves
                    g%pending_key(m) = ck
                    g%pending_moves(1:n_moves, m) = moves(1:n_moves)
                    g%pending_ids(1:n_moves, m) = ids_out(1:n_moves, m)
                    g%pending_path_len(m) = g%path_len
                    if (g%path_len > 0) then
                        g%pending_path_node(1:g%path_len, m) = g%path_node(1:g%path_len)
                        g%pending_path_edge(1:g%path_len, m) = g%path_edge(1:g%path_len)
                    end if

                    ! Mark leaf pending and add unscored virtual visits along path
                    g%nodes(node)%pending = 1_int8
                    do i = g%path_len, 1, -1
                        call unmake_move(g%b)
                        parent = g%path_node(i)
                        e_idx = g%path_edge(i)
                        g%edges(e_idx)%in_flight = g%edges(e_idx)%in_flight + 1
                        g%nodes(parent)%in_flight_total = g%nodes(parent)%in_flight_total + 1
                    end do
                    g%path_len = 0

                    if (n_moves > max_nm_out) max_nm_out = n_moves
                    ! If root itself is unexpanded, no second unique leaf exists yet
                    if (node == root) exit
                    cycle
                end if
                g%nodes(node)%has_terminal = 1_int8
                g%nodes(node)%terminal_val = real(t_val, real32)
            end if

            if (g%path_len == 0) then
                call finish_game(g, g%nodes(node)%terminal_val, .false.)
                return
            else
                g%searched = g%searched + 1
                call backup_path(g, g%nodes(node)%terminal_val)
            end if
        end do

        if (g%pending_count > 0) then
            ! Duplicate last valid leaf into any remaining columns with pending_valid = 0
            do m = g%pending_count + 1, lpg
                states_out(:, m) = states_out(:, g%pending_count)
                ids_out(:, m) = ids_out(:, g%pending_count)
                g%pending_valid(m) = 0_int8
            end do
            request_leaves = .true.
        end if
    end function request_leaves

    subroutine accept_leaves(g, lpg, cache_enabled, eval_gen, answers_col, tc)
        type(GameState), intent(inout) :: g
        integer(int32), intent(in) :: lpg, eval_gen
        logical, intent(in) :: cache_enabled
        real(real32), intent(in) :: answers_col(MAX_LEGAL + 1, lpg)
        type(ThreadEvalCache), intent(inout), optional :: tc

        integer(int32) :: m, node, nm, fe, k, plen, i, parent, e_idx, slot
        integer(int64) :: ck
        real(real32) :: val, p_val
        logical :: use_cache

        use_cache = cache_enabled .and. present(tc)

        do m = 1, lpg
            if (g%pending_valid(m) == 0_int8) cycle
            node = g%pending_node(m)
            nm = g%pending_nm(m)
            g%nodes(node)%pending = 0_int8

            if (g%edge_used + nm > g%edge_cap) call grow_edges(g, nm)
            fe = g%edge_used + 1
            g%edge_used = g%edge_used + nm

            g%nodes(node)%first_edge = fe
            g%nodes(node)%n_moves = int(nm, int16)
            g%nodes(node)%expanded = 1_int8
            val = answers_col(MAX_LEGAL + 1, m)
            g%nodes(node)%v = val

            do k = 0, nm - 1
                g%edges(fe + k)%move = g%pending_moves(k + 1, m)
                g%edges(fe + k)%action_id = g%pending_ids(k + 1, m)
                g%edges(fe + k)%child = 0
                g%edges(fe + k)%n = 0
                g%edges(fe + k)%in_flight = 0
                g%edges(fe + k)%w = 0.0_real32
                g%edges(fe + k)%prior = answers_col(k + 1, m)
            end do

            if (use_cache .and. nm <= CACHE_MAX_NM) then
                ck = g%pending_key(m)
                if (ck /= 0_int64) then
                    slot = int(iand(ieor(ck, ishft(ck, -32)), int(tc%mask, int64)), int32) + 1
                    tc%entries(slot)%key = ck
                    tc%entries(slot)%gen = eval_gen
                    tc%entries(slot)%nm = int(nm, int16)
                    tc%entries(slot)%val = val
                    do k = 1, nm
                        p_val = max(0.0_real32, min(1.0_real32, answers_col(k, m)))
                        tc%entries(slot)%priors(k) = int(p_val * 32767.0_real32 + 0.5_real32, int16)
                    end do
                end if
            end if

            plen = g%pending_path_len(m)
            if (plen > 0) then
                g%searched = g%searched + 1
                do i = plen, 1, -1
                    val = -val
                    parent = g%pending_path_node(i, m)
                    e_idx = g%pending_path_edge(i, m)
                    g%edges(e_idx)%in_flight = g%edges(e_idx)%in_flight - 1
                    g%nodes(parent)%in_flight_total = g%nodes(parent)%in_flight_total - 1
                    g%edges(e_idx)%n = g%edges(e_idx)%n + 1
                    g%edges(e_idx)%w = g%edges(e_idx)%w + val
                    g%nodes(parent)%total = g%nodes(parent)%total + 1
                end do
            end if
        end do
        g%pending_count = 0
        g%pending_valid = 0_int8
    end subroutine accept_leaves

    ! --- Pool lifecycle & OpenMP execution ---

    subroutine pool_create_v2(pool, n_slots, games_per_slot, visits, fast_visits, full_prob, &
                              forced_k, leaves_per_game, plies, n_threads, seed)
        type(SelfPlayPool), intent(out) :: pool
        integer(int32), intent(in) :: n_slots, games_per_slot, visits, fast_visits
        real(real32),   intent(in) :: full_prob, forced_k
        integer(int32), intent(in) :: leaves_per_game, plies, n_threads
        integer(int64), intent(in) :: seed

        integer(int32) :: s, j, v, fv, lpg, p, nt
        integer(int64) :: sm, g_seed
        real(real32)   :: fp, fk

        call init_attack_tables()
        v = max(1, min(32000, visits))
        fv = max(1, min(v, fast_visits))
        lpg = max(1, min(MAX_LEAVES_PER_GAME, leaves_per_game))
        fp = max(0.0_real32, min(1.0_real32, full_prob))
        fk = max(0.0_real32, forced_k)
        p = max(1, min(MAX_HIST, plies))
        nt = max(1, n_threads)

        pool%n_slots = n_slots
        pool%games_per_slot = games_per_slot
        pool%visits = v
        pool%fast_visits = fv
        pool%full_prob = fp
        pool%forced_k = fk
        pool%leaves_per_game = lpg
        pool%plies = p
        pool%n_threads = nt
        pool%cache_enabled = .false.
        pool%eval_gen = 1
        allocate(pool%slots(n_slots))
        allocate(pool%scratch(nt))

        sm = seed
        do s = 1, n_slots
            allocate(pool%slots(s)%games(games_per_slot))
            allocate(pool%slots(s)%finished(games_per_slot))
            pool%slots(s)%n_finished = 0
            do j = 1, games_per_slot
                g_seed = splitmix64(sm)
                call init_game(pool%slots(s)%games(j), v, fv, fp, fk, lpg, p, g_seed)
            end do
        end do
    end subroutine pool_create_v2

    subroutine pool_create(pool, n_slots, games_per_slot, visits, plies, n_threads, seed)
        type(SelfPlayPool), intent(out) :: pool
        integer(int32), intent(in) :: n_slots, games_per_slot, visits, plies, n_threads
        integer(int64), intent(in) :: seed

        call pool_create_v2(pool, n_slots, games_per_slot, visits, visits, 1.0_real32, 0.0_real32, &
                            1, plies, n_threads, seed)
    end subroutine pool_create

    subroutine pool_set_v2_options(pool, fast_early_stop, single_move_skip, &
                                   resign_threshold, resign_plies, resign_disable_prob, &
                                   draw_adj_ply, draw_adj_halfmove, draw_adj_threshold, draw_adj_plies)
        type(SelfPlayPool), intent(inout) :: pool
        logical,        intent(in) :: fast_early_stop, single_move_skip
        real(real32),   intent(in) :: resign_threshold, resign_disable_prob, draw_adj_threshold
        integer(int32), intent(in) :: resign_plies, draw_adj_ply, draw_adj_halfmove, draw_adj_plies
        integer(int32) :: s, j

        do s = 1, pool%n_slots
            do j = 1, pool%games_per_slot
                pool%slots(s)%games(j)%fast_early_stop = fast_early_stop
                pool%slots(s)%games(j)%single_move_skip = single_move_skip
                pool%slots(s)%games(j)%resign_threshold = resign_threshold
                pool%slots(s)%games(j)%resign_plies = max(1, resign_plies)
                pool%slots(s)%games(j)%resign_disable_prob = max(0.0_real32, min(1.0_real32, resign_disable_prob))
                pool%slots(s)%games(j)%draw_adj_ply = max(0, draw_adj_ply)
                pool%slots(s)%games(j)%draw_adj_halfmove = max(0, draw_adj_halfmove)
                pool%slots(s)%games(j)%draw_adj_threshold = max(0.0_real32, draw_adj_threshold)
                pool%slots(s)%games(j)%draw_adj_plies = max(1, draw_adj_plies)
                pool%slots(s)%games(j)%adj_disabled = &
                    (pool%slots(s)%games(j)%resign_disable_prob > 0.0_real32) .and. &
                    (real(rng_u01(pool%slots(s)%games(j)%rng), real32) < pool%slots(s)%games(j)%resign_disable_prob)
            end do
        end do
    end subroutine pool_set_v2_options

    subroutine pool_set_eval_cache(pool, cache_mb)
        type(SelfPlayPool), intent(inout) :: pool
        integer(int32), intent(in) :: cache_mb
        integer(int64) :: target_entries
        integer(int32) :: n_ent, t

        if (allocated(pool%t_cache)) deallocate(pool%t_cache)
        if (cache_mb <= 0) then
            pool%cache_enabled = .false.
            return
        end if

        target_entries = (int(cache_mb, int64) * 1024_int64 * 1024_int64) / &
                         (int(pool%n_threads, int64) * 152_int64)
        n_ent = 1024
        do while (int(n_ent, int64) * 2_int64 <= target_entries .and. n_ent < 1048576)
            n_ent = n_ent * 2
        end do

        allocate(pool%t_cache(pool%n_threads))
        do t = 1, pool%n_threads
            pool%t_cache(t)%mask = n_ent - 1
            allocate(pool%t_cache(t)%entries(n_ent))
        end do
        pool%cache_enabled = .true.
        pool%eval_gen = 1
    end subroutine pool_set_eval_cache

    subroutine pool_bump_eval_gen(pool)
        type(SelfPlayPool), intent(inout) :: pool
        pool%eval_gen = pool%eval_gen + 1
    end subroutine pool_bump_eval_gen

    subroutine pool_destroy(pool)
        type(SelfPlayPool), intent(inout) :: pool
        if (allocated(pool%slots)) deallocate(pool%slots)
        if (allocated(pool%scratch)) deallocate(pool%scratch)
        if (allocated(pool%t_cache)) deallocate(pool%t_cache)
    end subroutine pool_destroy

    subroutine pool_accept_and_step_slot(pool, slot_idx, do_accept, answers_in, states_out, ids_out, widest, searched, n_finished)
        type(SelfPlayPool), intent(inout) :: pool
        integer(int32), intent(in) :: slot_idx
        logical, intent(in) :: do_accept
        real(real32), intent(in) :: answers_in(MAX_LEGAL + 1, pool%games_per_slot * pool%leaves_per_game)
        integer(int8), intent(out) :: states_out(STATE_BYTES, pool%games_per_slot * pool%leaves_per_game)
        integer(int16), intent(out) :: ids_out(MAX_LEGAL, pool%games_per_slot * pool%leaves_per_game)
        integer(int32), intent(out) :: widest, searched, n_finished

        integer(int32) :: j, g_count, lpg, col0, nm, w_acc, s_acc, k, tid, ev_gen
        integer(int8)  :: st_buf(STATE_BYTES, MAX_LEAVES_PER_GAME)
        integer(int16) :: id_buf(MAX_LEGAL, MAX_LEAVES_PER_GAME)
        logical        :: got, ce

        g_count = pool%games_per_slot
        lpg = pool%leaves_per_game
        w_acc = 0
        s_acc = 0
        ce = pool%cache_enabled
        ev_gen = pool%eval_gen

        !$omp parallel do num_threads(pool%n_threads) schedule(dynamic, 1) &
        !$omp private(j, col0, tid, st_buf, id_buf, nm, got) reduction(max:w_acc) reduction(+:s_acc)
        do j = 1, g_count
            tid = omp_get_thread_num() + 1
            if (tid < 1 .or. tid > size(pool%scratch)) tid = 1
            col0 = (j - 1) * lpg
            if (ce) then
                if (do_accept) then
                    call accept_leaves(pool%slots(slot_idx)%games(j), lpg, ce, ev_gen, &
                                       answers_in(:, col0 + 1:col0 + lpg), pool%t_cache(tid))
                end if
                pool%slots(slot_idx)%games(j)%has_finished = .false.
                got = request_leaves(pool%slots(slot_idx)%games(j), lpg, pool%scratch(tid), &
                                     ce, ev_gen, pool%t_cache(tid), &
                                     st_buf(:, 1:lpg), id_buf(:, 1:lpg), nm)
                do while (.not. got)
                    s_acc = s_acc + pool%slots(slot_idx)%games(j)%searched
                    call reinit_game_with_existing_rng(pool%slots(slot_idx)%games(j))
                    got = request_leaves(pool%slots(slot_idx)%games(j), lpg, pool%scratch(tid), &
                                         ce, ev_gen, pool%t_cache(tid), &
                                         st_buf(:, 1:lpg), id_buf(:, 1:lpg), nm)
                end do
            else
                if (do_accept) then
                    call accept_leaves(pool%slots(slot_idx)%games(j), lpg, .false., ev_gen, &
                                       answers_in(:, col0 + 1:col0 + lpg))
                end if
                pool%slots(slot_idx)%games(j)%has_finished = .false.
                got = request_leaves(pool%slots(slot_idx)%games(j), lpg, pool%scratch(tid), &
                                     .false., ev_gen, &
                                     states_out=st_buf(:, 1:lpg), ids_out=id_buf(:, 1:lpg), max_nm_out=nm)
                do while (.not. got)
                    s_acc = s_acc + pool%slots(slot_idx)%games(j)%searched
                    call reinit_game_with_existing_rng(pool%slots(slot_idx)%games(j))
                    got = request_leaves(pool%slots(slot_idx)%games(j), lpg, pool%scratch(tid), &
                                         .false., ev_gen, &
                                         states_out=st_buf(:, 1:lpg), ids_out=id_buf(:, 1:lpg), max_nm_out=nm)
                end do
            end if
            s_acc = s_acc + pool%slots(slot_idx)%games(j)%searched
            pool%slots(slot_idx)%games(j)%searched = 0
            states_out(:, col0 + 1:col0 + lpg) = st_buf(:, 1:lpg)
            ids_out(:, col0 + 1:col0 + lpg) = id_buf(:, 1:lpg)
            if (nm > w_acc) w_acc = nm
        end do
        !$omp end parallel do

        k = 0
        do j = 1, g_count
            if (pool%slots(slot_idx)%games(j)%has_finished) then
                k = k + 1
                call move_finished(pool%slots(slot_idx)%games(j)%fin, pool%slots(slot_idx)%finished(k))
                pool%slots(slot_idx)%games(j)%has_finished = .false.
            end if
        end do
        pool%slots(slot_idx)%n_finished = k
        widest = w_acc
        searched = s_acc
        n_finished = k
    end subroutine pool_accept_and_step_slot

    subroutine pool_step_slot(pool, slot_idx, states_out, ids_out, widest, searched, n_finished)
        type(SelfPlayPool), intent(inout) :: pool
        integer(int32), intent(in) :: slot_idx
        integer(int8), intent(out) :: states_out(STATE_BYTES, pool%games_per_slot * pool%leaves_per_game)
        integer(int16), intent(out) :: ids_out(MAX_LEGAL, pool%games_per_slot * pool%leaves_per_game)
        integer(int32), intent(out) :: widest, searched, n_finished
        real(real32) :: dummy_ans(MAX_LEGAL + 1, 1)

        call pool_accept_and_step_slot(pool, slot_idx, .false., dummy_ans, states_out, ids_out, &
                                       widest, searched, n_finished)
    end subroutine pool_step_slot

    subroutine pool_accept_and_step_slot_nhwc(pool, slot_idx, do_accept, answers_in, nhwc_out, ids_out, widest, searched, n_finished)
        type(SelfPlayPool), intent(inout) :: pool
        integer(int32), intent(in) :: slot_idx
        logical, intent(in) :: do_accept
        real(real32), intent(in) :: answers_in(MAX_LEGAL + 1, pool%games_per_slot * pool%leaves_per_game)
        integer(int8), intent(out) :: nhwc_out(64, 8, 8, pool%games_per_slot * pool%leaves_per_game)
        integer(int16), intent(out) :: ids_out(MAX_LEGAL, pool%games_per_slot * pool%leaves_per_game)
        integer(int32), intent(out) :: widest, searched, n_finished

        integer(int32) :: j, m, g_count, lpg, col0, last_valid, nm, w_acc, s_acc, k, tid, ev_gen
        integer(int8)  :: st_buf(STATE_BYTES, MAX_LEAVES_PER_GAME)
        integer(int16) :: id_buf(MAX_LEGAL, MAX_LEAVES_PER_GAME)
        logical        :: got, ce

        g_count = pool%games_per_slot
        lpg = pool%leaves_per_game
        w_acc = 0
        s_acc = 0
        ce = pool%cache_enabled
        ev_gen = pool%eval_gen

        !$omp parallel do num_threads(pool%n_threads) schedule(dynamic, 1) &
        !$omp private(j, m, col0, last_valid, tid, st_buf, id_buf, nm, got) reduction(max:w_acc) reduction(+:s_acc)
        do j = 1, g_count
            tid = omp_get_thread_num() + 1
            if (tid < 1 .or. tid > size(pool%scratch)) tid = 1
            col0 = (j - 1) * lpg
            if (ce) then
                if (do_accept) then
                    call accept_leaves(pool%slots(slot_idx)%games(j), lpg, ce, ev_gen, &
                                       answers_in(:, col0 + 1:col0 + lpg), pool%t_cache(tid))
                end if
                pool%slots(slot_idx)%games(j)%has_finished = .false.
                got = request_leaves(pool%slots(slot_idx)%games(j), lpg, pool%scratch(tid), &
                                     ce, ev_gen, pool%t_cache(tid), &
                                     st_buf(:, 1:lpg), id_buf(:, 1:lpg), nm)
                do while (.not. got)
                    s_acc = s_acc + pool%slots(slot_idx)%games(j)%searched
                    call reinit_game_with_existing_rng(pool%slots(slot_idx)%games(j))
                    got = request_leaves(pool%slots(slot_idx)%games(j), lpg, pool%scratch(tid), &
                                         ce, ev_gen, pool%t_cache(tid), &
                                         st_buf(:, 1:lpg), id_buf(:, 1:lpg), nm)
                end do
            else
                if (do_accept) then
                    call accept_leaves(pool%slots(slot_idx)%games(j), lpg, .false., ev_gen, &
                                       answers_in(:, col0 + 1:col0 + lpg))
                end if
                pool%slots(slot_idx)%games(j)%has_finished = .false.
                got = request_leaves(pool%slots(slot_idx)%games(j), lpg, pool%scratch(tid), &
                                     .false., ev_gen, &
                                     states_out=st_buf(:, 1:lpg), ids_out=id_buf(:, 1:lpg), max_nm_out=nm)
                do while (.not. got)
                    s_acc = s_acc + pool%slots(slot_idx)%games(j)%searched
                    call reinit_game_with_existing_rng(pool%slots(slot_idx)%games(j))
                    got = request_leaves(pool%slots(slot_idx)%games(j), lpg, pool%scratch(tid), &
                                         .false., ev_gen, &
                                         states_out=st_buf(:, 1:lpg), ids_out=id_buf(:, 1:lpg), max_nm_out=nm)
                end do
            end if
            s_acc = s_acc + pool%slots(slot_idx)%games(j)%searched
            pool%slots(slot_idx)%games(j)%searched = 0

            last_valid = 1
            do m = 1, lpg
                if (pool%slots(slot_idx)%games(j)%pending_valid(m) /= 0_int8) then
                    call unpack_single_state_nhwc(st_buf(:, m), nhwc_out(:, :, :, col0 + m))
                    last_valid = m
                else
                    nhwc_out(:, :, :, col0 + m) = nhwc_out(:, :, :, col0 + last_valid)
                end if
            end do
            ids_out(:, col0 + 1:col0 + lpg) = id_buf(:, 1:lpg)
            if (nm > w_acc) w_acc = nm
        end do
        !$omp end parallel do

        k = 0
        do j = 1, g_count
            if (pool%slots(slot_idx)%games(j)%has_finished) then
                k = k + 1
                call move_finished(pool%slots(slot_idx)%games(j)%fin, pool%slots(slot_idx)%finished(k))
                pool%slots(slot_idx)%games(j)%has_finished = .false.
            end if
        end do
        pool%slots(slot_idx)%n_finished = k
        widest = w_acc
        searched = s_acc
        n_finished = k
    end subroutine pool_accept_and_step_slot_nhwc

    subroutine pool_step_slot_nhwc(pool, slot_idx, nhwc_out, ids_out, widest, searched, n_finished)
        type(SelfPlayPool), intent(inout) :: pool
        integer(int32), intent(in) :: slot_idx
        integer(int8), intent(out) :: nhwc_out(64, 8, 8, pool%games_per_slot * pool%leaves_per_game)
        integer(int16), intent(out) :: ids_out(MAX_LEGAL, pool%games_per_slot * pool%leaves_per_game)
        integer(int32), intent(out) :: widest, searched, n_finished
        real(real32) :: dummy_ans(MAX_LEGAL + 1, 1)

        call pool_accept_and_step_slot_nhwc(pool, slot_idx, .false., dummy_ans, nhwc_out, ids_out, &
                                            widest, searched, n_finished)
    end subroutine pool_step_slot_nhwc

    subroutine pool_accept_slot(pool, slot_idx, answers_in)
        type(SelfPlayPool), intent(inout) :: pool
        integer(int32), intent(in) :: slot_idx
        real(real32), intent(in) :: answers_in(MAX_LEGAL + 1, pool%games_per_slot * pool%leaves_per_game)
        integer(int32) :: j, g_count, lpg, col0, tid, ev_gen
        logical :: ce

        g_count = pool%games_per_slot
        lpg = pool%leaves_per_game
        ce = pool%cache_enabled
        ev_gen = pool%eval_gen
        !$omp parallel do num_threads(pool%n_threads) schedule(dynamic, 1) private(j, col0, tid)
        do j = 1, g_count
            tid = omp_get_thread_num() + 1
            if (tid < 1 .or. tid > size(pool%t_cache)) tid = 1
            col0 = (j - 1) * lpg
            if (ce) then
                call accept_leaves(pool%slots(slot_idx)%games(j), lpg, ce, ev_gen, &
                                   answers_in(:, col0 + 1:col0 + lpg), pool%t_cache(tid))
            else
                call accept_leaves(pool%slots(slot_idx)%games(j), lpg, .false., ev_gen, &
                                   answers_in(:, col0 + 1:col0 + lpg))
            end if
        end do
        !$omp end parallel do
    end subroutine pool_accept_slot

    subroutine pool_finished_meta(pool, slot_idx, game_idx, n_rows, width, capped)
        type(SelfPlayPool), intent(in) :: pool
        integer(int32), intent(in) :: slot_idx, game_idx
        integer(int32), intent(out) :: n_rows, width, capped

        n_rows = pool%slots(slot_idx)%finished(game_idx)%n_rows
        width = pool%slots(slot_idx)%finished(game_idx)%width
        capped = pool%slots(slot_idx)%finished(game_idx)%capped
    end subroutine pool_finished_meta

    subroutine pool_copy_finished(pool, slot_idx, game_idx, states_out, ids_out, visits_out, wdl_out)
        type(SelfPlayPool), intent(in) :: pool
        integer(int32), intent(in) :: slot_idx, game_idx
        integer(int8), intent(out) :: states_out(STATE_BYTES, pool%slots(slot_idx)%finished(game_idx)%n_rows)
        integer(int16), intent(out) :: ids_out(pool%slots(slot_idx)%finished(game_idx)%width, pool%slots(slot_idx)%finished(game_idx)%n_rows)
        integer(int16), intent(out) :: visits_out(pool%slots(slot_idx)%finished(game_idx)%width, pool%slots(slot_idx)%finished(game_idx)%n_rows)
        real(real32), intent(out) :: wdl_out(3, pool%slots(slot_idx)%finished(game_idx)%n_rows)

        states_out = pool%slots(slot_idx)%finished(game_idx)%states
        ids_out = pool%slots(slot_idx)%finished(game_idx)%ids
        visits_out = pool%slots(slot_idx)%finished(game_idx)%visits
        wdl_out = pool%slots(slot_idx)%finished(game_idx)%wdl
    end subroutine pool_copy_finished

    subroutine pool_copy_finished_v2(pool, slot_idx, game_idx, states_out, ids_out, visits_out, &
                                       wdl_out, q_root_out, moves_left_out, flags_out)
        type(SelfPlayPool), intent(in) :: pool
        integer(int32), intent(in) :: slot_idx, game_idx
        integer(int8),  intent(out) :: states_out(STATE_BYTES, pool%slots(slot_idx)%finished(game_idx)%n_rows)
        integer(int16), intent(out) :: ids_out(pool%slots(slot_idx)%finished(game_idx)%width, pool%slots(slot_idx)%finished(game_idx)%n_rows)
        integer(int16), intent(out) :: visits_out(pool%slots(slot_idx)%finished(game_idx)%width, pool%slots(slot_idx)%finished(game_idx)%n_rows)
        real(real32),   intent(out) :: wdl_out(3, pool%slots(slot_idx)%finished(game_idx)%n_rows)
        real(real32),   intent(out) :: q_root_out(pool%slots(slot_idx)%finished(game_idx)%n_rows)
        integer(int16), intent(out) :: moves_left_out(pool%slots(slot_idx)%finished(game_idx)%n_rows)
        integer(int8),  intent(out) :: flags_out(pool%slots(slot_idx)%finished(game_idx)%n_rows)

        states_out     = pool%slots(slot_idx)%finished(game_idx)%states
        ids_out        = pool%slots(slot_idx)%finished(game_idx)%ids
        visits_out     = pool%slots(slot_idx)%finished(game_idx)%visits
        wdl_out        = pool%slots(slot_idx)%finished(game_idx)%wdl
        q_root_out     = pool%slots(slot_idx)%finished(game_idx)%q_root
        moves_left_out = pool%slots(slot_idx)%finished(game_idx)%moves_left
        flags_out      = pool%slots(slot_idx)%finished(game_idx)%flags
    end subroutine pool_copy_finished_v2

end module bb_search

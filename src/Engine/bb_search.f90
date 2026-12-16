module bb_search
    use iso_fortran_env, only: int8, int16, int32, int64, real32, real64
    use precomputed_attack_tables, only: WHITE, BLACK, N_ACTIONS, MAX_LEGAL, STATE_BYTES, init_attack_tables
    use bitboard_engine
    implicit none
    private

    public :: SelfPlayPool
    public :: pool_create, pool_destroy, pool_step_slot, pool_accept_slot
    public :: pool_finished_meta, pool_copy_finished

    type :: MCTSNode
        integer(int32) :: first_edge = 0
        integer(int16) :: n_moves = 0_int16
        integer(int8)  :: expanded = 0_int8
        integer(int8)  :: has_terminal = 0_int8
        real(real32)   :: v = 0.0_real32
        real(real32)   :: terminal_val = 0.0_real32
        integer(int32) :: total = 0
    end type MCTSNode

    type :: MCTSEdge
        integer(int32) :: move = 0
        integer(int32) :: child = 0
        integer(int32) :: n = 0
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
    end type FinishedGame

    type :: GameState
        type(Board) :: b
        integer(int64) :: rng(4) = 0_int64
        integer(int32) :: budget = 128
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

        integer(int32) :: pending_node = 0
        integer(int32) :: pending_nm = 0
        integer(int32) :: pending_moves(MAX_LEGAL) = 0
        integer(int16) :: pending_ids(MAX_LEGAL) = 0_int16

        integer(int32) :: n_rows = 0
        integer(int8),  allocatable :: row_states(:, :)
        integer(int16), allocatable :: row_ids(:, :)
        integer(int16), allocatable :: row_visits(:, :)
        integer(int16), allocatable :: row_n_moves(:)
        integer(int8),  allocatable :: row_turn(:)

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
        integer(int32) :: plies = 192
        integer(int32) :: n_threads = 1
        type(SlotState), allocatable :: slots(:)
    end type SelfPlayPool

contains

    ! --- RNG: splitmix64 + xoshiro256** + Marsaglia-Tsang Dirichlet(0.3) ---

    integer(int64) function splitmix64(state)
        integer(int64), intent(inout) :: state
        integer(int64) :: z
        state = state + ior(ishft(int(z'9E3779B9', int64), 32), int(z'7F4A7C15', int64))
        z = state
        z = ieor(z, ishft(z, -30)) * ior(ishft(int(z'BF58476D', int64), 32), int(z'1CE4E5B9', int64))
        z = ieor(z, ishft(z, -27)) * ior(ishft(int(z'94D049BB', int64), 32), int(z'133111EB', int64))
        splitmix64 = ieor(z, ishft(z, -31))
    end function splitmix64

    pure integer(int64) function rotl64(x, k)
        integer(int64), intent(in) :: x
        integer(int32), intent(in) :: k
        rotl64 = ior(ishft(x, k), ishft(x, k - 64))
    end function rotl64

    integer(int64) function rng_u64(s)
        integer(int64), intent(inout) :: s(4)
        integer(int64) :: res, t
        res = rotl64(s(2) * 5_int64, 7) * 9_int64
        t = ishft(s(2), 17)
        s(3) = ieor(s(3), s(1))
        s(4) = ieor(s(4), s(2))
        s(2) = ieor(s(2), s(3))
        s(1) = ieor(s(1), s(4))
        s(3) = ieor(s(3), t)
        s(4) = rotl64(s(4), 45)
        rng_u64 = res
    end function rng_u64

    real(real64) function rng_u01(s)
        integer(int64), intent(inout) :: s(4)
        integer(int64) :: u
        ! 53-bit uniform in (0, 1)
        u = ishft(rng_u64(s), -11)
        rng_u01 = (real(u, real64) + 0.5_real64) * 1.1102230246251565e-16_real64
    end function rng_u01

    integer(int32) function rng_int(s, n)
        integer(int64), intent(inout) :: s(4)
        integer(int32), intent(in) :: n
        integer(int64) :: r
        ! Upper 32 bits are high quality in xoshiro256**
        r = ishft(rng_u64(s), -32)
        rng_int = int(mod(r, int(n, int64)), int32)
    end function rng_int

    real(real64) function rng_normal(s)
        integer(int64), intent(inout) :: s(4)
        real(real64) :: u1, u2
        u1 = rng_u01(s)
        u2 = rng_u01(s)
        rng_normal = sqrt(-2.0_real64 * log(u1)) * cos(6.2831853071795864769_real64 * u2)
    end function rng_normal

    real(real64) function rng_gamma_03(s)
        integer(int64), intent(inout) :: s(4)
        ! Sample Gamma(0.3) via Gamma(1.3) * U^(1/0.3) using Marsaglia-Tsang
        real(real64), parameter :: d = 1.3_real64 - 1.0_real64 / 3.0_real64
        real(real64), parameter :: inv_alpha = 1.0_real64 / 0.3_real64
        real(real64) :: c, x, v, u, g13

        c = 1.0_real64 / sqrt(9.0_real64 * d)
        do
            do
                x = rng_normal(s)
                v = 1.0_real64 + c * x
                if (v > 0.0_real64) exit
            end do
            v = v * v * v
            u = rng_u01(s)
            if (u < 1.0_real64 - 0.0331_real64 * (x * x) * (x * x)) then
                g13 = d * v
                exit
            end if
            if (log(u) < 0.5_real64 * x * x + d * (1.0_real64 - v + log(v))) then
                g13 = d * v
                exit
            end if
        end do
        rng_gamma_03 = g13 * (rng_u01(s) ** inv_alpha)
    end function rng_gamma_03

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

    subroutine init_game(g, visits, cap, seed)
        type(GameState), intent(inout) :: g
        integer(int32), intent(in) :: visits, cap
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
        g%cap = cap

        if (.not. allocated(g%nodes)) then
            g%node_cap = max(512, 2 * visits + 64)
            g%edge_cap = g%node_cap * 36
            allocate(g%nodes(g%node_cap))
            allocate(g%edges(g%edge_cap))
            allocate(g%row_states(STATE_BYTES, cap))
            allocate(g%row_ids(MAX_LEGAL, cap))
            allocate(g%row_visits(MAX_LEGAL, cap))
            allocate(g%row_n_moves(cap))
            allocate(g%row_turn(cap))
        end if

        call reset_game(g)
        g%has_finished = .false.
        ! Unused parameters warning avoided; n_open is random opening ply count 0..8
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
        g%need_noise = .true.
        g%searched = 0
        g%path_len = 0
        g%pending_node = 0
        g%pending_nm = 0
        g%n_rows = 0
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

    subroutine compact_tree(g)
        type(GameState), intent(inout) :: g
        integer(int32), allocatable :: remap(:), q(:)
        type(MCTSNode), allocatable :: tmp_nodes(:)
        type(MCTSEdge), allocatable :: tmp_edges(:)
        integer(int32) :: head, new_n, new_e, old_u, old_fe, nm, k, old_c

        allocate(remap(g%node_used))
        allocate(q(g%node_used))
        allocate(tmp_nodes(g%node_used))
        allocate(tmp_edges(max(1, g%edge_used)))
        remap = 0

        new_n = 1
        new_e = 0
        q(1) = g%root
        remap(g%root) = 1
        head = 1

        do while (head <= new_n)
            old_u = q(head)
            tmp_nodes(head) = g%nodes(old_u)
            if (tmp_nodes(head)%expanded == 1_int8) then
                old_fe = g%nodes(old_u)%first_edge
                nm = int(g%nodes(old_u)%n_moves, int32)
                tmp_nodes(head)%first_edge = new_e + 1
                do k = 1, nm
                    tmp_edges(new_e + k) = g%edges(old_fe + k - 1)
                    old_c = tmp_edges(new_e + k)%child
                    if (old_c > 0) then
                        if (remap(old_c) == 0) then
                            new_n = new_n + 1
                            remap(old_c) = new_n
                            q(new_n) = old_c
                        end if
                        tmp_edges(new_e + k)%child = remap(old_c)
                    end if
                end do
                new_e = new_e + nm
            end if
            head = head + 1
        end do

        g%nodes(1:new_n) = tmp_nodes(1:new_n)
        if (new_e > 0) g%edges(1:new_e) = tmp_edges(1:new_e)
        g%root = 1
        g%node_used = new_n
        g%edge_used = new_e
    end subroutine compact_tree

    ! --- Search operations ---

    integer(int32) function select_edge(g, node)
        type(GameState), intent(in) :: g
        integer(int32), intent(in) :: node
        integer(int32) :: fe, nm, k, e_idx, en, best_k
        real(real32) :: fpu, c_puct, q, score, best_score

        fpu = g%nodes(node)%v - 0.2_real32
        c_puct = 1.5_real32 * sqrt(real(1 + g%nodes(node)%total, real32))
        fe = g%nodes(node)%first_edge
        nm = int(g%nodes(node)%n_moves, int32)
        best_k = 0
        best_score = -1.0e30_real32
        do k = 0, nm - 1
            e_idx = fe + k
            en = g%edges(e_idx)%n
            if (en > 0) then
                q = g%edges(e_idx)%w / real(en, real32)
            else
                q = fpu
            end if
            score = q + c_puct * g%edges(e_idx)%prior / real(1 + en, real32)
            if (k == 0 .or. score > best_score) then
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

    subroutine finish_game(g, val_in, capped)
        type(GameState), intent(inout) :: g
        real(real32), intent(in) :: val_in
        logical, intent(in) :: capped
        integer(int32) :: n_rows, width, j, nm, final_turn
        real(real32) :: val, v, uncertain

        if (g%n_rows <= 0) then
            g%has_finished = .false.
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

        allocate(g%fin%states(STATE_BYTES, n_rows))
        allocate(g%fin%ids(width, n_rows))
        allocate(g%fin%visits(width, n_rows))
        allocate(g%fin%wdl(3, n_rows))

        g%fin%ids = int(N_ACTIONS, int16)
        g%fin%visits = 0_int16

        do j = 1, n_rows
            nm = int(g%row_n_moves(j), int32)
            g%fin%states(:, j) = g%row_states(:, j)
            g%fin%ids(1:nm, j) = g%row_ids(1:nm, j)
            g%fin%visits(1:nm, j) = g%row_visits(1:nm, j)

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
            else
                g%fin%wdl(1, j) = max(v, 0.0_real32)
                g%fin%wdl(2, j) = 1.0_real32 - abs(v)
                g%fin%wdl(3, j) = max(-v, 0.0_real32)
            end if
        end do

        g%has_finished = .true.
    end subroutine finish_game

    logical function request_leaf(g, state_out, ids_out, n_moves_out)
        type(GameState), intent(inout) :: g
        integer(int8), intent(out) :: state_out(STATE_BYTES)
        integer(int16), intent(out) :: ids_out(MAX_LEGAL)
        integer(int32), intent(out) :: n_moves_out

        integer(int32) :: root, fe, nm, r, k, best_k, e_idx, child, node, occ
        integer(int32) :: best_n, tot, pick, cum
        integer(int32) :: moves(MAX_LEGAL), n_moves
        real(real32) :: w_sum
        logical :: is_term
        real :: t_val

        request_leaf = .false.
        n_moves_out = 0

        do
            root = g%root
            if (g%nodes(root)%expanded == 1_int8 .and. g%need_noise) then
                call add_dirichlet_noise(g, g%nodes(root)%first_edge, int(g%nodes(root)%n_moves, int32))
                g%need_noise = .false.
            end if

            if (g%nodes(root)%expanded == 1_int8 .and. g%nodes(root)%total >= g%budget) then
                fe = g%nodes(root)%first_edge
                nm = int(g%nodes(root)%n_moves, int32)
                if (g%n_rows >= g%cap) then
                    w_sum = 0.0_real32
                    do k = 0, nm - 1
                        w_sum = w_sum + g%edges(fe + k)%w
                    end do
                    call finish_game(g, w_sum / real(g%nodes(root)%total, real32), .true.)
                    return
                end if

                r = g%n_rows + 1
                g%n_rows = r
                occ = count_occurrences(g%b)
                call encode_board(g%b, occ, g%row_states(:, r))
                g%row_n_moves(r) = int(nm, int16)
                g%row_turn(r) = int(g%b%turn, int8)
                do k = 0, nm - 1
                    g%row_ids(k + 1, r) = g%edges(fe + k)%action_id
                    g%row_visits(k + 1, r) = int(g%edges(fe + k)%n, int16)
                end do

                if (r <= 24) then
                    tot = g%nodes(root)%total
                    pick = rng_int(g%rng, tot)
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

                call make_move(g%b, g%edges(fe + best_k)%move)
                child = g%edges(fe + best_k)%child
                if (child == 0) child = alloc_node(g)
                g%root = child
                g%need_noise = .true.

                if (g%node_used > g%budget + 64 .or. g%edge_used > (g%edge_cap * 3) / 4) then
                    call compact_tree(g)
                end if
                cycle
            end if

            node = root
            g%path_len = 0
            do while (g%nodes(node)%expanded == 1_int8)
                best_k = select_edge(g, node)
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

            if (g%nodes(node)%has_terminal == 0_int8) then
                call generate_legal_moves(g%b, moves, n_moves)
                occ = count_occurrences(g%b)
                call terminal_value(g%b, occ, n_moves, is_term, t_val)
                if (.not. is_term) then
                    call encode_board(g%b, occ, state_out)
                    call fill_move_ids(g%b, moves, n_moves, ids_out)
                    if (n_moves < MAX_LEGAL) ids_out(n_moves + 1:MAX_LEGAL) = int(N_ACTIONS, int16)

                    g%pending_node = node
                    g%pending_nm = n_moves
                    g%pending_moves(1:n_moves) = moves(1:n_moves)
                    g%pending_ids(1:n_moves) = ids_out(1:n_moves)
                    n_moves_out = n_moves
                    request_leaf = .true.
                    return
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
    end function request_leaf

    subroutine accept_leaf(g, answer_col)
        type(GameState), intent(inout) :: g
        real(real32), intent(in) :: answer_col(MAX_LEGAL + 1)
        integer(int32) :: node, nm, fe, k
        real(real32) :: val

        node = g%pending_node
        nm = g%pending_nm
        if (g%edge_used + nm > g%edge_cap) call grow_edges(g, nm)
        fe = g%edge_used + 1
        g%edge_used = g%edge_used + nm

        g%nodes(node)%first_edge = fe
        g%nodes(node)%n_moves = int(nm, int16)
        g%nodes(node)%expanded = 1_int8
        val = answer_col(MAX_LEGAL + 1)
        g%nodes(node)%v = val

        do k = 0, nm - 1
            g%edges(fe + k)%move = g%pending_moves(k + 1)
            g%edges(fe + k)%action_id = g%pending_ids(k + 1)
            g%edges(fe + k)%child = 0
            g%edges(fe + k)%n = 0
            g%edges(fe + k)%w = 0.0_real32
            g%edges(fe + k)%prior = answer_col(k + 1)
        end do

        if (g%path_len > 0) g%searched = g%searched + 1
        call backup_path(g, val)
    end subroutine accept_leaf

    ! --- Pool lifecycle & OpenMP execution ---

    subroutine pool_create(pool, n_slots, games_per_slot, visits, plies, n_threads, seed)
        type(SelfPlayPool), intent(out) :: pool
        integer(int32), intent(in) :: n_slots, games_per_slot, visits, plies, n_threads
        integer(int64), intent(in) :: seed
        integer(int32) :: s, j
        integer(int64) :: sm, g_seed

        call init_attack_tables()
        pool%n_slots = n_slots
        pool%games_per_slot = games_per_slot
        pool%visits = visits
        pool%plies = plies
        pool%n_threads = max(1, n_threads)
        allocate(pool%slots(n_slots))

        sm = seed
        do s = 1, n_slots
            allocate(pool%slots(s)%games(games_per_slot))
            allocate(pool%slots(s)%finished(games_per_slot))
            pool%slots(s)%n_finished = 0
            do j = 1, games_per_slot
                g_seed = splitmix64(sm)
                call init_game(pool%slots(s)%games(j), visits, plies, g_seed)
            end do
        end do
    end subroutine pool_create

    subroutine pool_destroy(pool)
        type(SelfPlayPool), intent(inout) :: pool
        if (allocated(pool%slots)) deallocate(pool%slots)
    end subroutine pool_destroy

    subroutine pool_step_slot(pool, slot_idx, states_out, ids_out, widest, searched, n_finished)
        type(SelfPlayPool), intent(inout) :: pool
        integer(int32), intent(in) :: slot_idx
        integer(int8), intent(out) :: states_out(STATE_BYTES, pool%games_per_slot)
        integer(int16), intent(out) :: ids_out(MAX_LEGAL, pool%games_per_slot)
        integer(int32), intent(out) :: widest, searched, n_finished

        integer(int32) :: j, g_count, nm, w_acc, s_acc, k
        integer(int8)  :: st_buf(STATE_BYTES)
        integer(int16) :: id_buf(MAX_LEGAL)
        logical        :: got

        g_count = pool%games_per_slot
        w_acc = 0
        s_acc = 0

        !$omp parallel do num_threads(pool%n_threads) schedule(dynamic, 8) &
        !$omp private(j, st_buf, id_buf, nm, got) reduction(max:w_acc) reduction(+:s_acc)
        do j = 1, g_count
            pool%slots(slot_idx)%games(j)%has_finished = .false.
            got = request_leaf(pool%slots(slot_idx)%games(j), st_buf, id_buf, nm)
            do while (.not. got)
                s_acc = s_acc + pool%slots(slot_idx)%games(j)%searched
                call reinit_game_with_existing_rng(pool%slots(slot_idx)%games(j))
                got = request_leaf(pool%slots(slot_idx)%games(j), st_buf, id_buf, nm)
            end do
            s_acc = s_acc + pool%slots(slot_idx)%games(j)%searched
            pool%slots(slot_idx)%games(j)%searched = 0
            states_out(:, j) = st_buf
            ids_out(:, j) = id_buf
            if (nm > w_acc) w_acc = nm
        end do
        !$omp end parallel do

        ! Note: we must capture fin BEFORE reinit_game_with_existing_rng clears has_finished!
        k = 0
        do j = 1, g_count
            if (pool%slots(slot_idx)%games(j)%has_finished) then
                k = k + 1
                pool%slots(slot_idx)%finished(k) = pool%slots(slot_idx)%games(j)%fin
                pool%slots(slot_idx)%games(j)%has_finished = .false.
            end if
        end do
        pool%slots(slot_idx)%n_finished = k
        widest = w_acc
        searched = s_acc
        n_finished = k
    end subroutine pool_step_slot

    subroutine pool_accept_slot(pool, slot_idx, answers_in)
        type(SelfPlayPool), intent(inout) :: pool
        integer(int32), intent(in) :: slot_idx
        real(real32), intent(in) :: answers_in(MAX_LEGAL + 1, pool%games_per_slot)
        integer(int32) :: j, g_count

        g_count = pool%games_per_slot
        !$omp parallel do num_threads(pool%n_threads) schedule(dynamic, 8) private(j)
        do j = 1, g_count
            call accept_leaf(pool%slots(slot_idx)%games(j), answers_in(:, j))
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

end module bb_search

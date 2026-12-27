module bb_uci_search
    use iso_fortran_env, only: int8, int16, int32, int64, real32
    use precomputed_attack_tables, only: WHITE, BLACK, PAWN, KING, QUEEN, ROOK, BISHOP, KNIGHT, &
                                         CASTLE_WK, CASTLE_WQ, CASTLE_BK, CASTLE_BQ, &
                                         N_ACTIONS, MAX_LEGAL, STATE_BYTES, init_attack_tables
    use bitboard_engine
    implicit none
    private

    public :: UCISearch, MAX_UCI_BATCH, MAX_PV_BYTES
    public :: uci_create, uci_destroy, uci_new_game
    public :: uci_set_position, uci_position_info
    public :: uci_collect_batch, uci_accept_batch, uci_best_move, uci_root_stats

    integer(int32), parameter :: MAX_UCI_BATCH = 512
    integer(int32), parameter :: MAX_PV_BYTES = 160
    integer(int32), parameter :: MAX_PV_PLIES = 16
    integer(int32), parameter :: INIT_NODE_CAP = 16384
    integer(int32), parameter :: INIT_EDGE_CAP = INIT_NODE_CAP * 36

    type :: UCINode
        integer(int32) :: first_edge = 0
        integer(int16) :: n_moves = 0_int16
        integer(int8)  :: expanded = 0_int8
        integer(int8)  :: has_terminal = 0_int8
        integer(int8)  :: pending = 0_int8
        real(real32)   :: v = 0.0_real32
        real(real32)   :: terminal_val = 0.0_real32
        integer(int32) :: total = 0
        integer(int32) :: in_flight_total = 0
    end type UCINode

    type :: UCIEdge
        integer(int32) :: move = 0
        integer(int32) :: child = 0
        integer(int32) :: n = 0
        integer(int32) :: in_flight = 0
        real(real32)   :: w = 0.0_real32
        real(real32)   :: prior = 0.0_real32
        integer(int16) :: action_id = 0_int16
    end type UCIEdge

    type :: UCISearch
        type(Board) :: b
        character(len=256) :: root_fen = 'startpos'
        integer(int32) :: root_fen_len = 8
        integer(int32) :: root_moves(MAX_HIST) = 0
        integer(int32) :: root_n_moves = 0

        type(UCINode), allocatable :: nodes(:)
        type(UCIEdge), allocatable :: edges(:)
        integer(int32) :: node_cap = 0
        integer(int32) :: edge_cap = 0
        integer(int32) :: node_used = 0
        integer(int32) :: edge_used = 0
        integer(int32) :: root = 1
        integer(int32) :: mate_edge = -1

        integer(int32) :: path_node(MAX_HIST) = 0
        integer(int32) :: path_edge(MAX_HIST) = 0
        integer(int32) :: path_len = 0

        integer(int32) :: pending_count = 0
        integer(int32) :: pending_node(MAX_UCI_BATCH) = 0
        integer(int32) :: pending_nm(MAX_UCI_BATCH) = 0
        integer(int32) :: pending_moves(MAX_LEGAL, MAX_UCI_BATCH) = 0
        integer(int16) :: pending_ids(MAX_LEGAL, MAX_UCI_BATCH) = 0
        integer(int32) :: pending_path_len(MAX_UCI_BATCH) = 0
        integer(int32), allocatable :: pending_path_node(:, :)
        integer(int32), allocatable :: pending_path_edge(:, :)
    end type UCISearch

contains

    subroutine move_to_uci(mv, str_out, len_out)
        integer(int32), intent(in) :: mv
        character(len=8), intent(out) :: str_out
        integer(int32), intent(out) :: len_out
        integer(int32) :: fsq, tsq, pr

        str_out = '        '
        fsq = mv_from(mv)
        tsq = mv_to(mv)
        pr = mv_promo(mv)
        str_out(1:1) = char(ichar('a') + iand(fsq, 7))
        str_out(2:2) = char(ichar('1') + ishft(fsq, -3))
        str_out(3:3) = char(ichar('a') + iand(tsq, 7))
        str_out(4:4) = char(ichar('1') + ishft(tsq, -3))
        if (pr /= 0) then
            select case (pr)
            case (QUEEN);  str_out(5:5) = 'q'
            case (ROOK);   str_out(5:5) = 'r'
            case (BISHOP); str_out(5:5) = 'b'
            case (KNIGHT); str_out(5:5) = 'n'
            case default;  str_out(5:5) = 'q'
            end select
            len_out = 5
        else
            len_out = 4
        end if
    end subroutine move_to_uci

    logical function validate_and_load_fen(fen, b) result(ok)
        character(len=*), intent(in) :: fen
        type(Board), intent(out) :: b

        integer(int32) :: n, i, field, fstart, fend, rk, fl, ranks_seen
        integer(int32) :: f_cnt(6), f_start(6), f_end(6)
        integer(int32) :: wk_cnt, bk_cnt, opp_ksq, hm, fm
        integer(int64) :: occ_all
        character(len=1) :: ch
        logical :: ep_ok

        ok = .false.
        n = len_trim(fen)
        if (n <= 0) return

        ! Split into space-separated fields (must be exactly 6)
        i = 1
        field = 0
        do while (i <= n)
            do while (i <= n .and. fen(i:i) == ' ')
                i = i + 1
            end do
            if (i > n) exit
            field = field + 1
            if (field > 6) return
            f_start(field) = i
            do while (i <= n .and. fen(i:i) /= ' ')
                i = i + 1
            end do
            f_end(field) = i - 1
            f_cnt(field) = f_end(field) - f_start(field) + 1
        end do
        if (field /= 6) return

        ! Field 1: piece placement (8 ranks x 8 files, valid chars, no pawns on rank 1/8)
        rk = 7
        fl = 0
        ranks_seen = 1
        do i = f_start(1), f_end(1)
            ch = fen(i:i)
            if (ch == '/') then
                if (fl /= 8) return
                ranks_seen = ranks_seen + 1
                if (ranks_seen > 8) return
                rk = rk - 1
                fl = 0
            else if (ch >= '1' .and. ch <= '8') then
                fl = fl + (ichar(ch) - ichar('0'))
                if (fl > 8) return
            else if (index('PNBRQKpnbrqk', ch) > 0) then
                if ((ch == 'P' .or. ch == 'p') .and. (rk == 0 .or. rk == 7)) return
                fl = fl + 1
                if (fl > 8) return
            else
                return
            end if
        end do
        if (ranks_seen /= 8 .or. fl /= 8) return

        ! Field 2: side to move
        if (f_cnt(2) /= 1) return
        ch = fen(f_start(2):f_start(2))
        if (ch /= 'w' .and. ch /= 'b') return

        ! Field 3: castling rights
        fstart = f_start(3); fend = f_end(3)
        if (f_cnt(3) == 1 .and. fen(fstart:fstart) == '-') then
            continue
        else
            do i = fstart, fend
                if (index('KQkq', fen(i:i)) == 0) return
            end do
        end if

        ! Field 4: en passant square
        fstart = f_start(4); fend = f_end(4)
        ep_ok = .false.
        if (f_cnt(4) == 1 .and. fen(fstart:fstart) == '-') then
            ep_ok = .true.
        else if (f_cnt(4) == 2) then
            if (fen(fstart:fstart) >= 'a' .and. fen(fstart:fstart) <= 'h' .and. &
                fen(fend:fend) >= '1' .and. fen(fend:fend) <= '8') then
                ep_ok = .true.
            end if
        end if
        if (.not. ep_ok) return

        ! Field 5: halfmove clock (>= 0)
        hm = 0
        do i = f_start(5), f_end(5)
            ch = fen(i:i)
            if (ch < '0' .or. ch > '9') return
            hm = hm * 10 + (ichar(ch) - ichar('0'))
            if (hm > 100000) return
        end do

        ! Field 6: fullmove number (>= 1)
        fm = 0
        do i = f_start(6), f_end(6)
            ch = fen(i:i)
            if (ch < '0' .or. ch > '9') return
            fm = fm * 10 + (ichar(ch) - ichar('0'))
            if (fm > 100000) return
        end do
        if (fm < 1) return

        call board_from_fen(fen(1:n), b)

        ! Exactly one king per side
        wk_cnt = popcnt(b%bb(KING, WHITE))
        bk_cnt = popcnt(b%bb(KING, BLACK))
        if (wk_cnt /= 1 .or. bk_cnt /= 1) return

        ! Non-side-to-move king must not be in check
        opp_ksq = trailz(b%bb(KING, 1 - b%turn))
        occ_all = ior(b%occ(WHITE), b%occ(BLACK))
        if (attackers_to(b, opp_ksq, b%turn, occ_all) /= 0_int64) return

        ok = .true.
    end function validate_and_load_fen

    logical function parse_uci_move(b, uci, mv_out) result(ok)
        type(Board), intent(in) :: b
        character(len=*), intent(in) :: uci
        integer(int32), intent(out) :: mv_out

        integer(int32) :: n, f_fl, f_rk, t_fl, t_rk, fsq, tsq, pr
        integer(int32) :: moves(MAX_LEGAL), nm, j
        character(len=1) :: pch

        ok = .false.
        mv_out = 0
        n = len_trim(uci)
        if (n /= 4 .and. n /= 5) return
        if (uci(1:1) < 'a' .or. uci(1:1) > 'h') return
        if (uci(2:2) < '1' .or. uci(2:2) > '8') return
        if (uci(3:3) < 'a' .or. uci(3:3) > 'h') return
        if (uci(4:4) < '1' .or. uci(4:4) > '8') return
        f_fl = ichar(uci(1:1)) - ichar('a')
        f_rk = ichar(uci(2:2)) - ichar('1')
        t_fl = ichar(uci(3:3)) - ichar('a')
        t_rk = ichar(uci(4:4)) - ichar('1')
        fsq = f_rk * 8 + f_fl
        tsq = t_rk * 8 + t_fl
        pr = 0
        if (n == 5) then
            pch = uci(5:5)
            select case (pch)
            case ('q', 'Q'); pr = QUEEN
            case ('r', 'R'); pr = ROOK
            case ('b', 'B'); pr = BISHOP
            case ('n', 'N'); pr = KNIGHT
            case default; return
            end select
        end if

        call generate_legal_moves(b, moves, nm)
        do j = 1, nm
            if (mv_from(moves(j)) == fsq .and. mv_to(moves(j)) == tsq .and. mv_promo(moves(j)) == pr) then
                mv_out = moves(j)
                ok = .true.
                return
            end if
        end do
    end function parse_uci_move

    ! --- Arena helpers ---

    subroutine reset_tree(ctx)
        type(UCISearch), intent(inout) :: ctx

        ctx%node_used = 1
        ctx%edge_used = 0
        ctx%root = 1
        ctx%nodes(1) = UCINode()
        ctx%mate_edge = -1
        ctx%path_len = 0
        ctx%pending_count = 0
    end subroutine reset_tree

    subroutine grow_nodes(ctx)
        type(UCISearch), intent(inout) :: ctx
        type(UCINode), allocatable :: tmp(:)
        integer(int32) :: new_cap

        new_cap = ctx%node_cap * 2
        allocate(tmp(new_cap))
        tmp(1:ctx%node_used) = ctx%nodes(1:ctx%node_used)
        call move_alloc(tmp, ctx%nodes)
        ctx%node_cap = new_cap
    end subroutine grow_nodes

    subroutine grow_edges(ctx, min_needed)
        type(UCISearch), intent(inout) :: ctx
        integer(int32), intent(in) :: min_needed
        type(UCIEdge), allocatable :: tmp(:)
        integer(int32) :: new_cap

        new_cap = max(ctx%edge_cap * 2, ctx%edge_used + min_needed + 2048)
        allocate(tmp(new_cap))
        tmp(1:ctx%edge_used) = ctx%edges(1:ctx%edge_used)
        call move_alloc(tmp, ctx%edges)
        ctx%edge_cap = new_cap
    end subroutine grow_edges

    integer(int32) function alloc_node(ctx)
        type(UCISearch), intent(inout) :: ctx
        if (ctx%node_used >= ctx%node_cap) call grow_nodes(ctx)
        ctx%node_used = ctx%node_used + 1
        ctx%nodes(ctx%node_used) = UCINode()
        alloc_node = ctx%node_used
    end function alloc_node

    subroutine compact_tree(ctx)
        type(UCISearch), intent(inout) :: ctx
        integer(int32), allocatable :: remap(:), q(:)
        type(UCINode), allocatable :: tmp_nodes(:)
        type(UCIEdge), allocatable :: tmp_edges(:)
        integer(int32) :: head, new_n, new_e, old_u, old_fe, nm, k, old_c

        if (ctx%root == 1 .and. ctx%node_used == 1) then
            ctx%nodes(1)%in_flight_total = 0
            ctx%nodes(1)%pending = 0_int8
            ctx%pending_count = 0
            ctx%path_len = 0
            return
        end if

        allocate(remap(ctx%node_used))
        allocate(q(ctx%node_used))
        allocate(tmp_nodes(ctx%node_used))
        allocate(tmp_edges(max(1, ctx%edge_used)))
        remap = 0

        new_n = 1
        new_e = 0
        q(1) = ctx%root
        remap(ctx%root) = 1
        head = 1

        do while (head <= new_n)
            old_u = q(head)
            tmp_nodes(head) = ctx%nodes(old_u)
            tmp_nodes(head)%in_flight_total = 0
            tmp_nodes(head)%pending = 0_int8
            if (tmp_nodes(head)%expanded == 1_int8) then
                old_fe = ctx%nodes(old_u)%first_edge
                nm = int(ctx%nodes(old_u)%n_moves, int32)
                tmp_nodes(head)%first_edge = new_e + 1
                do k = 1, nm
                    tmp_edges(new_e + k) = ctx%edges(old_fe + k - 1)
                    tmp_edges(new_e + k)%in_flight = 0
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

        ctx%nodes(1:new_n) = tmp_nodes(1:new_n)
        if (new_e > 0) ctx%edges(1:new_e) = tmp_edges(1:new_e)
        ctx%root = 1
        ctx%node_used = new_n
        ctx%edge_used = new_e
        ctx%pending_count = 0
        ctx%path_len = 0
    end subroutine compact_tree

    ! --- Public lifecycle ---

    subroutine uci_create(ctx)
        type(UCISearch), intent(out) :: ctx

        call init_attack_tables()
        ctx%node_cap = INIT_NODE_CAP
        ctx%edge_cap = INIT_EDGE_CAP
        allocate(ctx%nodes(ctx%node_cap))
        allocate(ctx%edges(ctx%edge_cap))
        allocate(ctx%pending_path_node(MAX_HIST, MAX_UCI_BATCH))
        allocate(ctx%pending_path_edge(MAX_HIST, MAX_UCI_BATCH))
        call uci_new_game(ctx)
    end subroutine uci_create

    subroutine uci_destroy(ctx)
        type(UCISearch), intent(inout) :: ctx
        if (allocated(ctx%nodes)) deallocate(ctx%nodes)
        if (allocated(ctx%edges)) deallocate(ctx%edges)
        if (allocated(ctx%pending_path_node)) deallocate(ctx%pending_path_node)
        if (allocated(ctx%pending_path_edge)) deallocate(ctx%pending_path_edge)
    end subroutine uci_destroy

    subroutine uci_new_game(ctx)
        type(UCISearch), intent(inout) :: ctx

        call board_init_startpos(ctx%b)
        ctx%root_fen = 'startpos'
        ctx%root_fen_len = 8
        ctx%root_n_moves = 0
        call reset_tree(ctx)
    end subroutine uci_new_game

    ! Validates FEN and moves on a scratch board first; reuses subtree when possible.
    ! moves_flat contains n_moves packed 8-char UCI move slots (length n_moves*8).
    subroutine uci_set_position(ctx, fen_str, fen_len, moves_flat, n_moves, err_out)
        type(UCISearch), intent(inout) :: ctx
        character(len=*), intent(in) :: fen_str
        integer(int32), intent(in) :: fen_len, n_moves
        character(len=*), intent(in) :: moves_flat
        integer(int32), intent(out) :: err_out

        type(Board) :: scratch
        integer(int32) :: parsed(MAX_HIST)
        integer(int32) :: i, delta, node, fe, nm, k, found_child, mv
        character(len=256) :: canon_fen
        integer(int32) :: canon_len
        logical :: can_reuse, matched
        character(len=8) :: uci_tok

        err_out = 1
        if (n_moves < 0 .or. n_moves > MAX_HIST) return

        if (fen_len <= 0 .or. (fen_len == 8 .and. fen_str(1:8) == 'startpos')) then
            call board_init_startpos(scratch)
            canon_fen = 'startpos'
            canon_len = 8
        else
            if (fen_len > 256) return
            if (.not. validate_and_load_fen(fen_str(1:fen_len), scratch)) return
            canon_fen = ' '
            canon_fen(1:fen_len) = fen_str(1:fen_len)
            canon_len = fen_len
        end if

        do i = 1, n_moves
            uci_tok = moves_flat((i - 1) * 8 + 1 : i * 8)
            if (.not. parse_uci_move(scratch, uci_tok, mv)) return
            parsed(i) = mv
            call make_move(scratch, mv)
        end do

        ! Attempt tree reuse if same base FEN and move prefix matches
        can_reuse = .false.
        if (canon_len == ctx%root_fen_len .and. &
            canon_fen(1:canon_len) == ctx%root_fen(1:ctx%root_fen_len) .and. &
            n_moves >= ctx%root_n_moves) then
            matched = .true.
            do i = 1, ctx%root_n_moves
                if (parsed(i) /= ctx%root_moves(i)) then
                    matched = .false.
                    exit
                end if
            end do
            if (matched) then
                delta = n_moves - ctx%root_n_moves
                node = ctx%root
                do i = 1, delta
                    if (ctx%nodes(node)%expanded /= 1_int8) then
                        matched = .false.
                        exit
                    end if
                    fe = ctx%nodes(node)%first_edge
                    nm = int(ctx%nodes(node)%n_moves, int32)
                    found_child = 0
                    mv = parsed(ctx%root_n_moves + i)
                    do k = 0, nm - 1
                        if (ctx%edges(fe + k)%move == mv) then
                            found_child = ctx%edges(fe + k)%child
                            exit
                        end if
                    end do
                    if (found_child <= 0) then
                        matched = .false.
                        exit
                    end if
                    node = found_child
                end do
                if (matched) then
                    can_reuse = .true.
                    ctx%root = node
                    do i = 1, delta
                        call make_move(ctx%b, parsed(ctx%root_n_moves + i))
                    end do
                    call compact_tree(ctx)
                    ctx%mate_edge = -1
                    ctx%root_moves(1:n_moves) = parsed(1:n_moves)
                    ctx%root_n_moves = n_moves
                end if
            end if
        end if

        if (.not. can_reuse) then
            ctx%b = scratch
            ctx%root_fen = canon_fen
            ctx%root_fen_len = canon_len
            if (n_moves > 0) ctx%root_moves(1:n_moves) = parsed(1:n_moves)
            ctx%root_n_moves = n_moves
            call reset_tree(ctx)
        end if

        err_out = 0
    end subroutine uci_set_position

    subroutine uci_position_info(ctx, turn_out, n_legal_out, first_uci_out, first_len_out, root_total_out)
        type(UCISearch), intent(in) :: ctx
        integer(int32), intent(out) :: turn_out, n_legal_out, first_len_out, root_total_out
        character(len=8), intent(out) :: first_uci_out

        integer(int32) :: moves(MAX_LEGAL), nm

        turn_out = ctx%b%turn
        call generate_legal_moves(ctx%b, moves, nm)
        n_legal_out = nm
        if (nm > 0) then
            call move_to_uci(moves(1), first_uci_out, first_len_out)
        else
            first_uci_out = '0000    '
            first_len_out = 4
        end if
        root_total_out = ctx%nodes(ctx%root)%total
    end subroutine uci_position_info

    ! --- Competitive deterministic PUCT search ---

    integer(int32) function select_edge(ctx, node, blocked)
        type(UCISearch), intent(in) :: ctx
        integer(int32), intent(in) :: node
        integer(int8), intent(in), optional :: blocked(:)

        integer(int32) :: fe, nm, k, e_idx, en, inf, n_eff, tot_eff, best_k, child
        real(real32) :: fpu, c_puct, q, score, best_score

        fe = ctx%nodes(node)%first_edge
        nm = int(ctx%nodes(node)%n_moves, int32)
        tot_eff = ctx%nodes(node)%total + ctx%nodes(node)%in_flight_total
        fpu = ctx%nodes(node)%v - 0.2_real32
        c_puct = 1.5_real32 * sqrt(real(1 + tot_eff, real32))

        best_k = -1
        best_score = -1.0e30_real32
        do k = 0, nm - 1
            if (present(blocked)) then
                if (blocked(k + 1) /= 0_int8) cycle
            end if
            e_idx = fe + k
            child = ctx%edges(e_idx)%child
            if (child > 0) then
                if (ctx%nodes(child)%expanded == 0_int8 .and. ctx%nodes(child)%pending /= 0_int8) cycle
            end if
            en = ctx%edges(e_idx)%n
            inf = ctx%edges(e_idx)%in_flight
            n_eff = en + inf
            if (en > 0) then
                q = ctx%edges(e_idx)%w / real(en, real32)
            else
                q = fpu
            end if
            score = q + c_puct * ctx%edges(e_idx)%prior / real(1 + n_eff, real32)
            if (best_k < 0 .or. score > best_score) then
                best_score = score
                best_k = k
            end if
        end do
        select_edge = best_k
    end function select_edge

    subroutine backup_path(ctx, value_in)
        type(UCISearch), intent(inout) :: ctx
        real(real32), intent(in) :: value_in
        integer(int32) :: i, parent, e_idx
        real(real32) :: val

        val = value_in
        do i = ctx%path_len, 1, -1
            call unmake_move(ctx%b)
            val = -val
            parent = ctx%path_node(i)
            e_idx = ctx%path_edge(i)
            ctx%edges(e_idx)%n = ctx%edges(e_idx)%n + 1
            ctx%edges(e_idx)%w = ctx%edges(e_idx)%w + val
            ctx%nodes(parent)%total = ctx%nodes(parent)%total + 1
        end do
        ctx%path_len = 0
    end subroutine backup_path

    subroutine unwind_path(ctx)
        type(UCISearch), intent(inout) :: ctx
        integer(int32) :: i

        do i = ctx%path_len, 1, -1
            call unmake_move(ctx%b)
        end do
        ctx%path_len = 0
    end subroutine unwind_path

    subroutine clear_pending_leaves(ctx)
        type(UCISearch), intent(inout) :: ctx
        integer(int32) :: m, node, plen, i, parent, e_idx

        do m = 1, ctx%pending_count
            node = ctx%pending_node(m)
            ctx%nodes(node)%pending = 0_int8
            plen = ctx%pending_path_len(m)
            do i = plen, 1, -1
                parent = ctx%pending_path_node(i, m)
                e_idx = ctx%pending_path_edge(i, m)
                ctx%edges(e_idx)%in_flight = ctx%edges(e_idx)%in_flight - 1
                ctx%nodes(parent)%in_flight_total = ctx%nodes(parent)%in_flight_total - 1
            end do
        end do
        ctx%pending_count = 0
    end subroutine clear_pending_leaves

    recursive logical function descend_to_leaf(ctx, node, leaf_node) result(ok)
        type(UCISearch), intent(inout) :: ctx
        integer(int32), intent(in) :: node
        integer(int32), intent(out) :: leaf_node

        integer(int32) :: best_k, fe, e_idx, child
        integer(int8)  :: blocked(MAX_LEGAL)

        ok = .false.
        leaf_node = 0

        if (ctx%nodes(node)%expanded == 0_int8) then
            if (ctx%nodes(node)%pending /= 0_int8) return
            leaf_node = node
            ok = .true.
            return
        end if

        if (ctx%path_len >= MAX_HIST .or. ctx%b%ply >= MAX_HIST) return

        blocked = 0_int8
        fe = ctx%nodes(node)%first_edge
        do
            best_k = select_edge(ctx, node, blocked)
            if (best_k < 0) return

            e_idx = fe + best_k
            child = ctx%edges(e_idx)%child
            if (child == 0) then
                child = alloc_node(ctx)
                ctx%edges(e_idx)%child = child
            end if

            ctx%path_len = ctx%path_len + 1
            ctx%path_node(ctx%path_len) = node
            ctx%path_edge(ctx%path_len) = e_idx
            call make_move(ctx%b, ctx%edges(e_idx)%move)

            if (descend_to_leaf(ctx, child, leaf_node)) then
                ok = .true.
                return
            end if

            call unmake_move(ctx%b)
            ctx%path_len = ctx%path_len - 1
            blocked(best_k + 1) = 1_int8
        end do
    end function descend_to_leaf

    ! Collect up to min(max_batch, remaining_node_limit) unique unexpanded leaves.
    ! remaining_node_limit < 0 means unlimited; == 0 means stop immediately.
    subroutine uci_collect_batch(ctx, max_batch, remaining_node_limit, states_out, ids_out, nm_out, &
                                 actual_batch, terminals_backed_up, deepest, mate_found, done)
        type(UCISearch), intent(inout) :: ctx
        integer(int32), intent(in) :: max_batch, remaining_node_limit
        integer(int8),  intent(out) :: states_out(STATE_BYTES, max_batch)
        integer(int16), intent(out) :: ids_out(MAX_LEGAL, max_batch)
        integer(int32), intent(out) :: nm_out(max_batch)
        integer(int32), intent(out) :: actual_batch, terminals_backed_up, deepest, mate_found, done

        integer(int32) :: limit, root, node, occ, m, i, parent, e_idx, best_k, child
        integer(int32) :: moves(MAX_LEGAL), n_moves
        logical :: is_term, found
        real :: t_val

        actual_batch = 0
        terminals_backed_up = 0
        deepest = 0
        mate_found = 0
        done = 0
        ctx%pending_count = 0

        if (max_batch <= 0) then
            done = 1
            return
        end if
        limit = min(max_batch, MAX_UCI_BATCH)
        if (remaining_node_limit == 0) then
            done = 1
            return
        else if (remaining_node_limit > 0) then
            limit = min(limit, remaining_node_limit)
        end if

        root = ctx%root
        do
            if (ctx%pending_count >= limit) exit
            if (remaining_node_limit > 0 .and. (terminals_backed_up + ctx%pending_count) >= remaining_node_limit) exit

            ctx%path_len = 0
            if (ctx%pending_count == 0) then
                node = root
                found = .true.
                do while (ctx%nodes(node)%expanded == 1_int8)
                    if (ctx%path_len >= MAX_HIST .or. ctx%b%ply >= MAX_HIST) then
                        found = .false.
                        exit
                    end if
                    best_k = select_edge(ctx, node)
                    if (best_k < 0) then
                        found = .false.
                        exit
                    end if
                    e_idx = ctx%nodes(node)%first_edge + best_k
                    ctx%path_len = ctx%path_len + 1
                    ctx%path_node(ctx%path_len) = node
                    ctx%path_edge(ctx%path_len) = e_idx
                    call make_move(ctx%b, ctx%edges(e_idx)%move)
                    child = ctx%edges(e_idx)%child
                    if (child == 0) then
                        child = alloc_node(ctx)
                        ctx%edges(e_idx)%child = child
                    end if
                    node = child
                end do
            else
                found = descend_to_leaf(ctx, root, node)
            end if

            if (.not. found) then
                call unwind_path(ctx)
                ! Only terminate if no leaves could be collected for this batch;
                ! otherwise flush the partial batch and keep searching.
                if (ctx%pending_count == 0) done = 1
                exit
            end if

            if (ctx%path_len > deepest) deepest = ctx%path_len

            if (ctx%nodes(node)%has_terminal == 0_int8) then
                call generate_legal_moves(ctx%b, moves, n_moves)
                occ = count_occurrences(ctx%b)
                call terminal_value(ctx%b, occ, n_moves, is_term, t_val)
                if (.not. is_term) then
                    m = ctx%pending_count + 1
                    call encode_board(ctx%b, occ, states_out(:, m))
                    call fill_move_ids(ctx%b, moves, n_moves, ids_out(:, m))
                    nm_out(m) = n_moves

                    ctx%pending_count = m
                    ctx%pending_node(m) = node
                    ctx%pending_nm(m) = n_moves
                    ctx%pending_moves(1:n_moves, m) = moves(1:n_moves)
                    ctx%pending_ids(1:n_moves, m) = ids_out(1:n_moves, m)
                    ctx%pending_path_len(m) = ctx%path_len
                    if (ctx%path_len > 0) then
                        ctx%pending_path_node(1:ctx%path_len, m) = ctx%path_node(1:ctx%path_len)
                        ctx%pending_path_edge(1:ctx%path_len, m) = ctx%path_edge(1:ctx%path_len)
                    end if

                    ctx%nodes(node)%pending = 1_int8
                    do i = ctx%path_len, 1, -1
                        call unmake_move(ctx%b)
                        parent = ctx%path_node(i)
                        e_idx = ctx%path_edge(i)
                        ctx%edges(e_idx)%in_flight = ctx%edges(e_idx)%in_flight + 1
                        ctx%nodes(parent)%in_flight_total = ctx%nodes(parent)%in_flight_total + 1
                    end do
                    ctx%path_len = 0

                    ! Unexpanded root has only 1 unique leaf until expanded
                    if (node == root) exit
                    cycle
                end if
                ctx%nodes(node)%has_terminal = 1_int8
                ctx%nodes(node)%terminal_val = real(t_val, real32)
            end if

            if (ctx%path_len == 0) then
                done = 1
                exit
            else
                if (ctx%path_len == 1 .and. ctx%nodes(node)%terminal_val == -1.0_real32) then
                    ctx%mate_edge = ctx%path_edge(1)
                    call backup_path(ctx, ctx%nodes(node)%terminal_val)
                    terminals_backed_up = terminals_backed_up + 1
                    call clear_pending_leaves(ctx)
                    mate_found = 1
                    done = 1
                    actual_batch = 0
                    return
                end if
                call backup_path(ctx, ctx%nodes(node)%terminal_val)
                terminals_backed_up = terminals_backed_up + 1
            end if
        end do

        actual_batch = ctx%pending_count
    end subroutine uci_collect_batch

    subroutine uci_accept_batch(ctx, stride, count, priors_in, values_in)
        type(UCISearch), intent(inout) :: ctx
        integer(int32), intent(in) :: stride, count
        real(real32),   intent(in) :: priors_in(stride, count)
        real(real32),   intent(in) :: values_in(count)

        integer(int32) :: m, node, nm, fe, k, plen, i, parent, e_idx
        real(real32) :: val

        do m = 1, min(count, ctx%pending_count)
            node = ctx%pending_node(m)
            nm = ctx%pending_nm(m)
            ctx%nodes(node)%pending = 0_int8

            if (ctx%edge_used + nm > ctx%edge_cap) call grow_edges(ctx, nm)
            fe = ctx%edge_used + 1
            ctx%edge_used = ctx%edge_used + nm

            ctx%nodes(node)%first_edge = fe
            ctx%nodes(node)%n_moves = int(nm, int16)
            ctx%nodes(node)%expanded = 1_int8
            val = values_in(m)
            ctx%nodes(node)%v = val

            do k = 0, nm - 1
                ctx%edges(fe + k)%move = ctx%pending_moves(k + 1, m)
                ctx%edges(fe + k)%action_id = ctx%pending_ids(k + 1, m)
                ctx%edges(fe + k)%child = 0
                ctx%edges(fe + k)%n = 0
                ctx%edges(fe + k)%in_flight = 0
                ctx%edges(fe + k)%w = 0.0_real32
                ctx%edges(fe + k)%prior = priors_in(k + 1, m)
            end do

            plen = ctx%pending_path_len(m)
            do i = plen, 1, -1
                val = -val
                parent = ctx%pending_path_node(i, m)
                e_idx = ctx%pending_path_edge(i, m)
                ctx%edges(e_idx)%in_flight = ctx%edges(e_idx)%in_flight - 1
                ctx%nodes(parent)%in_flight_total = ctx%nodes(parent)%in_flight_total - 1
                ctx%edges(e_idx)%n = ctx%edges(e_idx)%n + 1
                ctx%edges(e_idx)%w = ctx%edges(e_idx)%w + val
                ctx%nodes(parent)%total = ctx%nodes(parent)%total + 1
            end do
        end do
        ctx%pending_count = 0
    end subroutine uci_accept_batch

    subroutine uci_best_move(ctx, uci_out, uci_len_out, root_total_out, best_n_out, best_q_out, &
                             pv_out, pv_len_out)
        type(UCISearch), intent(in) :: ctx
        character(len=8), intent(out) :: uci_out
        integer(int32), intent(out) :: uci_len_out, root_total_out, best_n_out, pv_len_out
        real(real32),   intent(out) :: best_q_out
        character(len=MAX_PV_BYTES), intent(out) :: pv_out

        integer(int32) :: root, fe, nm, k, best_k, en, bn, cur_node, cur_edge, ply, mlen
        integer(int32) :: moves(MAX_LEGAL), lnm
        real(real32) :: q, bq, bp, p
        character(len=8) :: mstr

        uci_out = '0000    '
        uci_len_out = 4
        pv_out = ' '
        pv_len_out = 0
        best_n_out = 0
        best_q_out = 0.0_real32

        root = ctx%root
        root_total_out = ctx%nodes(root)%total

        if (ctx%mate_edge > 0) then
            call move_to_uci(ctx%edges(ctx%mate_edge)%move, uci_out, uci_len_out)
            best_n_out = max(1, ctx%edges(ctx%mate_edge)%n)
            best_q_out = 1.0_real32
            pv_out(1:uci_len_out) = uci_out(1:uci_len_out)
            pv_len_out = uci_len_out
            return
        end if

        if (ctx%nodes(root)%expanded /= 1_int8 .or. ctx%nodes(root)%n_moves <= 0_int16) then
            call generate_legal_moves(ctx%b, moves, lnm)
            if (lnm > 0) then
                call move_to_uci(moves(1), uci_out, uci_len_out)
                pv_out(1:uci_len_out) = uci_out(1:uci_len_out)
                pv_len_out = uci_len_out
            end if
            return
        end if

        fe = ctx%nodes(root)%first_edge
        nm = int(ctx%nodes(root)%n_moves, int32)
        best_k = 0
        bn = -1
        bq = -2.0_real32
        bp = -2.0_real32
        do k = 0, nm - 1
            en = ctx%edges(fe + k)%n
            if (en > 0) then
                q = ctx%edges(fe + k)%w / real(en, real32)
            else
                q = -2.0_real32
            end if
            p = ctx%edges(fe + k)%prior
            if (en > bn .or. (en == bn .and. q > bq) .or. (en == bn .and. q == bq .and. p > bp)) then
                bn = en
                bq = q
                bp = p
                best_k = k
            end if
        end do

        cur_edge = fe + best_k
        call move_to_uci(ctx%edges(cur_edge)%move, uci_out, uci_len_out)
        best_n_out = max(0, bn)
        if (bn > 0) then
            best_q_out = bq
        else
            best_q_out = ctx%nodes(root)%v
        end if

        ! Build PV up to MAX_PV_PLIES
        pv_out(1:uci_len_out) = uci_out(1:uci_len_out)
        pv_len_out = uci_len_out
        cur_node = ctx%edges(cur_edge)%child
        do ply = 2, MAX_PV_PLIES
            if (cur_node <= 0) exit
            if (ctx%nodes(cur_node)%expanded /= 1_int8 .or. ctx%nodes(cur_node)%n_moves <= 0_int16) exit
            fe = ctx%nodes(cur_node)%first_edge
            nm = int(ctx%nodes(cur_node)%n_moves, int32)
            best_k = 0
            bn = -1
            bp = -2.0_real32
            do k = 0, nm - 1
                en = ctx%edges(fe + k)%n
                p = ctx%edges(fe + k)%prior
                if (en > bn .or. (en == bn .and. p > bp)) then
                    bn = en
                    bp = p
                    best_k = k
                end if
            end do
            if (bn <= 0) exit
            cur_edge = fe + best_k
            call move_to_uci(ctx%edges(cur_edge)%move, mstr, mlen)
            if (pv_len_out + 1 + mlen > MAX_PV_BYTES) exit
            pv_out(pv_len_out + 1:pv_len_out + 1) = ' '
            pv_out(pv_len_out + 2:pv_len_out + 1 + mlen) = mstr(1:mlen)
            pv_len_out = pv_len_out + 1 + mlen
            cur_node = ctx%edges(cur_edge)%child
        end do
    end subroutine uci_best_move

    subroutine uci_root_stats(ctx, max_out, n_out, ucis_out, visits_out, priors_out, qs_out, &
                              root_total_out, mate_idx_out)
        type(UCISearch), intent(in) :: ctx
        integer(int32), intent(in) :: max_out
        integer(int32), intent(out) :: n_out, root_total_out, mate_idx_out
        character(len=8), intent(out) :: ucis_out(max_out)
        integer(int32), intent(out) :: visits_out(max_out)
        real(real32), intent(out) :: priors_out(max_out), qs_out(max_out)

        integer(int32) :: root, fe, nm, k, e_idx, mlen
        integer(int32) :: moves(MAX_LEGAL), lnm

        n_out = 0
        root = ctx%root
        root_total_out = ctx%nodes(root)%total
        mate_idx_out = -1

        if (max_out <= 0) return

        if (ctx%nodes(root)%expanded == 1_int8 .and. ctx%nodes(root)%n_moves > 0_int16) then
            fe = ctx%nodes(root)%first_edge
            nm = min(int(ctx%nodes(root)%n_moves, int32), max_out)
            n_out = nm
            do k = 0, nm - 1
                e_idx = fe + k
                call move_to_uci(ctx%edges(e_idx)%move, ucis_out(k + 1), mlen)
                visits_out(k + 1) = ctx%edges(e_idx)%n
                priors_out(k + 1) = ctx%edges(e_idx)%prior
                if (ctx%edges(e_idx)%n > 0) then
                    qs_out(k + 1) = ctx%edges(e_idx)%w / real(ctx%edges(e_idx)%n, real32)
                else
                    qs_out(k + 1) = -2.0_real32
                end if
                if (ctx%mate_edge == e_idx) mate_idx_out = k
            end do
        else
            call generate_legal_moves(ctx%b, moves, lnm)
            n_out = min(lnm, max_out)
            root_total_out = 0
            do k = 1, n_out
                call move_to_uci(moves(k), ucis_out(k), mlen)
                visits_out(k) = 0
                priors_out(k) = 1.0_real32 / real(lnm, real32)
                qs_out(k) = -2.0_real32
            end do
        end if
    end subroutine uci_root_stats

end module bb_uci_search

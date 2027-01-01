module bitboard_engine
    use iso_fortran_env, only: int8, int16, int32, int64
    use bb_magic, only: rook_attacks, bishop_attacks, queen_attacks
    use precomputed_attack_tables
    implicit none
    private

    public :: Board, MAX_HIST
    public :: FLAG_NONE, FLAG_EP, FLAG_CASTLE
    public :: pack_move, mv_from, mv_to, mv_promo, mv_flag
    public :: board_init_startpos, board_from_fen
    public :: attackers_to, checkers_mask, has_legal_en_passant, pos_key
    public :: generate_legal_moves, make_move, unmake_move
    public :: count_occurrences, has_insufficient_material, is_insufficient_material
    public :: terminal_value, move_to_action_id, fill_move_ids, encode_board
    public :: unpack_single_state_nhwc, unpack_states_nhwc
    public :: perft

    integer(int32), parameter :: MAX_HIST = 1024
    integer(int32), parameter :: FLAG_NONE = 0, FLAG_EP = 1, FLAG_CASTLE = 2

    type :: Board
        integer(int64) :: bb(1:6, 0:1) = 0_int64
        integer(int64) :: occ(0:1) = 0_int64
        integer(int8)  :: piece_on(0:63) = 0_int8
        integer(int32) :: turn = WHITE
        integer(int32) :: castle = 0
        integer(int32) :: ep_sq = -1
        integer(int32) :: halfmove = 0
        integer(int32) :: ply = 0
        integer(int64) :: hash = 0_int64
        integer(int64) :: hash_hist(0:MAX_HIST) = 0_int64
        integer(int32) :: move_hist(1:MAX_HIST) = 0
        integer(int8)  :: undo_cap(1:MAX_HIST) = 0_int8
        integer(int8)  :: undo_castle(1:MAX_HIST) = 0_int8
        integer(int8)  :: undo_ep(1:MAX_HIST) = -1_int8
        integer(int16) :: undo_halfmove(1:MAX_HIST) = 0_int16
    end type Board

contains

    pure integer(int32) function pack_move(from_sq, to_sq, promo, flag)
        integer(int32), intent(in) :: from_sq, to_sq, promo, flag
        pack_move = ior(from_sq, ior(ishft(to_sq, 6), ior(ishft(promo, 12), ishft(flag, 15))))
    end function pack_move

    pure integer(int32) function mv_from(mv)
        integer(int32), intent(in) :: mv
        mv_from = iand(mv, 63)
    end function mv_from

    pure integer(int32) function mv_to(mv)
        integer(int32), intent(in) :: mv
        mv_to = iand(ishft(mv, -6), 63)
    end function mv_to

    pure integer(int32) function mv_promo(mv)
        integer(int32), intent(in) :: mv
        mv_promo = iand(ishft(mv, -12), 7)
    end function mv_promo

    pure integer(int32) function mv_flag(mv)
        integer(int32), intent(in) :: mv
        mv_flag = iand(ishft(mv, -15), 3)
    end function mv_flag

    subroutine recompute_hash(b)
        type(Board), intent(inout) :: b
        integer(int32) :: sq, p, c
        integer(int64) :: h

        h = 0_int64
        do sq = 0, 63
            p = int(b%piece_on(sq), int32)
            if (p /= 0) then
                if (btest(b%occ(WHITE), sq)) then
                    c = WHITE
                else
                    c = BLACK
                end if
                h = ieor(h, zobrist_piece(sq, p, c))
            end if
        end do
        h = ieor(h, zobrist_castle(b%castle))
        if (b%turn == BLACK) h = ieor(h, zobrist_turn)
        b%hash = h
    end subroutine recompute_hash

    subroutine put_piece(b, sq, p, c)
        type(Board), intent(inout) :: b
        integer(int32), intent(in) :: sq, p, c

        b%bb(p, c) = ibset(b%bb(p, c), sq)
        b%occ(c) = ibset(b%occ(c), sq)
        b%piece_on(sq) = int(p, int8)
    end subroutine put_piece

    subroutine board_init_startpos(b)
        type(Board), intent(inout) :: b
        integer(int32) :: fl
        integer(int32), parameter :: back_rank(0:7) = (/ ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK /)

        call init_attack_tables()
        b%bb = 0_int64
        b%occ = 0_int64
        b%piece_on = 0_int8
        do fl = 0, 7
            call put_piece(b, fl, back_rank(fl), WHITE)
            call put_piece(b, 8 + fl, PAWN, WHITE)
            call put_piece(b, 48 + fl, PAWN, BLACK)
            call put_piece(b, 56 + fl, back_rank(fl), BLACK)
        end do
        b%turn = WHITE
        b%castle = 15
        b%ep_sq = -1
        b%halfmove = 0
        b%ply = 0
        call recompute_hash(b)
        b%hash_hist(0) = pos_key(b)
    end subroutine board_init_startpos

    subroutine board_from_fen(fen, b)
        character(len=*), intent(in) :: fen
        type(Board), intent(out) :: b
        integer(int32) :: i, n, rk, fl, sq, p, c, field, k_sq
        character(len=1) :: ch

        call init_attack_tables()
        b%bb = 0_int64
        b%occ = 0_int64
        b%piece_on = 0_int8
        b%turn = WHITE
        b%castle = 0
        b%ep_sq = -1
        b%halfmove = 0
        b%ply = 0

        n = len_trim(fen)
        i = 1
        do while (i <= n .and. fen(i:i) == ' ')
            i = i + 1
        end do

        rk = 7
        fl = 0
        field = 1
        do while (i <= n)
            ch = fen(i:i)
            if (ch == ' ') then
                do while (i <= n .and. fen(i:i) == ' ')
                    i = i + 1
                end do
                field = field + 1
                if (field > 5) exit
                cycle
            end if

            if (field == 1) then
                if (ch == '/') then
                    rk = rk - 1
                    fl = 0
                else if (ch >= '1' .and. ch <= '8') then
                    fl = fl + (ichar(ch) - ichar('0'))
                else
                    sq = rk * 8 + fl
                    c = WHITE
                    if (ch >= 'a' .and. ch <= 'z') c = BLACK
                    select case (ch)
                    case ('P', 'p'); p = PAWN
                    case ('N', 'n'); p = KNIGHT
                    case ('B', 'b'); p = BISHOP
                    case ('R', 'r'); p = ROOK
                    case ('Q', 'q'); p = QUEEN
                    case ('K', 'k'); p = KING
                    case default; p = 0
                    end select
                    if (p /= 0) call put_piece(b, sq, p, c)
                    fl = fl + 1
                end if
                i = i + 1
            else if (field == 2) then
                if (ch == 'w') then
                    b%turn = WHITE
                else
                    b%turn = BLACK
                end if
                i = i + 1
            else if (field == 3) then
                select case (ch)
                case ('K'); b%castle = ior(b%castle, CASTLE_WK)
                case ('Q'); b%castle = ior(b%castle, CASTLE_WQ)
                case ('k'); b%castle = ior(b%castle, CASTLE_BK)
                case ('q'); b%castle = ior(b%castle, CASTLE_BQ)
                end select
                i = i + 1
            else if (field == 4) then
                if (ch /= '-' .and. i + 1 <= n) then
                    fl = ichar(ch) - ichar('a')
                    rk = ichar(fen(i + 1:i + 1)) - ichar('1')
                    if (fl >= 0 .and. fl <= 7 .and. rk >= 0 .and. rk <= 7) then
                        b%ep_sq = rk * 8 + fl
                    end if
                    i = i + 2
                else
                    i = i + 1
                end if
            else if (field == 5) then
                if (ch >= '0' .and. ch <= '9') then
                    b%halfmove = b%halfmove * 10 + (ichar(ch) - ichar('0'))
                end if
                i = i + 1
            end if
        end do

        ! Clean castling rights like python-chess clean_castling_rights()
        if (b%bb(KING, WHITE) /= 0_int64) then
            k_sq = trailz(b%bb(KING, WHITE))
            if (k_sq /= 4) b%castle = iand(b%castle, not(ior(CASTLE_WK, CASTLE_WQ)))
        else
            b%castle = iand(b%castle, not(ior(CASTLE_WK, CASTLE_WQ)))
        end if
        if (.not. btest(b%bb(ROOK, WHITE), 7)) b%castle = iand(b%castle, not(CASTLE_WK))
        if (.not. btest(b%bb(ROOK, WHITE), 0)) b%castle = iand(b%castle, not(CASTLE_WQ))

        if (b%bb(KING, BLACK) /= 0_int64) then
            k_sq = trailz(b%bb(KING, BLACK))
            if (k_sq /= 60) b%castle = iand(b%castle, not(ior(CASTLE_BK, CASTLE_BQ)))
        else
            b%castle = iand(b%castle, not(ior(CASTLE_BK, CASTLE_BQ)))
        end if
        if (.not. btest(b%bb(ROOK, BLACK), 63)) b%castle = iand(b%castle, not(CASTLE_BK))
        if (.not. btest(b%bb(ROOK, BLACK), 56)) b%castle = iand(b%castle, not(CASTLE_BQ))

        call recompute_hash(b)
        b%hash_hist(0) = pos_key(b)
    end subroutine board_from_fen

    pure integer(int64) function attackers_to(b, sq, by_color, occ)
        type(Board), intent(in) :: b
        integer(int32), intent(in) :: sq, by_color
        integer(int64), intent(in) :: occ
        integer(int64) :: rq, bq

        rq = ior(b%bb(ROOK, by_color), b%bb(QUEEN, by_color))
        bq = ior(b%bb(BISHOP, by_color), b%bb(QUEEN, by_color))
        attackers_to = ior( &
            ior(iand(pawn_attacks(sq, 1 - by_color), b%bb(PAWN, by_color)), &
                iand(knight_attacks(sq), b%bb(KNIGHT, by_color))), &
            ior(iand(king_attacks(sq), b%bb(KING, by_color)), &
                ior(iand(rook_attacks(sq, occ), rq), &
                    iand(bishop_attacks(sq, occ), bq))))
    end function attackers_to

    pure integer(int64) function checkers_mask(b)
        type(Board), intent(in) :: b
        integer(int32) :: ksq
        integer(int64) :: occ_all

        if (b%bb(KING, b%turn) == 0_int64) then
            checkers_mask = 0_int64
            return
        end if
        ksq = trailz(b%bb(KING, b%turn))
        occ_all = ior(b%occ(WHITE), b%occ(BLACK))
        checkers_mask = attackers_to(b, ksq, 1 - b%turn, occ_all)
    end function checkers_mask

    pure logical function is_ep_legal(b, from_sq, ep_sq)
        type(Board), intent(in) :: b
        integer(int32), intent(in) :: from_sq, ep_sq
        integer(int32) :: us, them, ksq, cap_sq
        integer(int64) :: occ_all, occ_after, rq, bq, rem_pawns

        us = b%turn
        them = 1 - us
        ksq = trailz(b%bb(KING, us))
        if (us == WHITE) then
            cap_sq = ep_sq - 8
        else
            cap_sq = ep_sq + 8
        end if
        occ_all = ior(b%occ(WHITE), b%occ(BLACK))
        occ_after = ieor(occ_all, ior(ibset(0_int64, from_sq), ior(ibset(0_int64, cap_sq), ibset(0_int64, ep_sq))))
        rq = ior(b%bb(ROOK, them), b%bb(QUEEN, them))
        bq = ior(b%bb(BISHOP, them), b%bb(QUEEN, them))
        if (iand(rook_attacks(ksq, occ_after), rq) /= 0_int64) then
            is_ep_legal = .false.
            return
        end if
        if (iand(bishop_attacks(ksq, occ_after), bq) /= 0_int64) then
            is_ep_legal = .false.
            return
        end if
        if (iand(knight_attacks(ksq), b%bb(KNIGHT, them)) /= 0_int64) then
            is_ep_legal = .false.
            return
        end if
        rem_pawns = ibclr(b%bb(PAWN, them), cap_sq)
        if (iand(pawn_attacks(ksq, us), rem_pawns) /= 0_int64) then
            is_ep_legal = .false.
            return
        end if
        is_ep_legal = .true.
    end function is_ep_legal

    pure logical function has_legal_en_passant(b)
        type(Board), intent(in) :: b
        integer(int64) :: cands
        integer(int32) :: from_sq

        has_legal_en_passant = .false.
        if (b%ep_sq < 0) return
        cands = iand(b%bb(PAWN, b%turn), pawn_attacks(b%ep_sq, 1 - b%turn))
        do while (cands /= 0_int64)
            from_sq = trailz(cands)
            cands = iand(cands, cands - 1_int64)
            if (is_ep_legal(b, from_sq, b%ep_sq)) then
                has_legal_en_passant = .true.
                return
            end if
        end do
    end function has_legal_en_passant

    pure integer(int64) function pos_key(b)
        type(Board), intent(in) :: b
        if (has_legal_en_passant(b)) then
            pos_key = ieor(b%hash, zobrist_ep(b%ep_sq))
        else
            pos_key = b%hash
        end if
    end function pos_key

    subroutine emit_promotions(from_sq, to_sq, moves, n_moves)
        integer(int32), intent(in) :: from_sq, to_sq
        integer(int32), intent(inout) :: moves(:), n_moves

        n_moves = n_moves + 1; moves(n_moves) = pack_move(from_sq, to_sq, QUEEN, FLAG_NONE)
        n_moves = n_moves + 1; moves(n_moves) = pack_move(from_sq, to_sq, ROOK, FLAG_NONE)
        n_moves = n_moves + 1; moves(n_moves) = pack_move(from_sq, to_sq, BISHOP, FLAG_NONE)
        n_moves = n_moves + 1; moves(n_moves) = pack_move(from_sq, to_sq, KNIGHT, FLAG_NONE)
    end subroutine emit_promotions

    subroutine generate_legal_moves(b, moves, n_moves)
        type(Board), intent(in) :: b
        integer(int32), intent(out) :: moves(:)
        integer(int32), intent(out) :: n_moves

        integer(int32) :: us, them, ksq, from_sq, to_sq, psq, csq, n_check
        integer(int64) :: occ_all, occ_no_king, checkers, pinned, pinners, btw
        integer(int64) :: opp_rq, opp_bq, evasion_mask, valid_dst
        integer(int64) :: targets, pieces, pawns, push1, push2, cap_l, cap_r, promo_rank
        integer(int64) :: ep_cands, mask_a, mask_h

        n_moves = 0
        us = b%turn
        them = 1 - us
        ksq = trailz(b%bb(KING, us))
        occ_all = ior(b%occ(WHITE), b%occ(BLACK))
        occ_no_king = ieor(occ_all, ibset(0_int64, ksq))

        checkers = attackers_to(b, ksq, them, occ_all)
        n_check = popcnt(checkers)

        ! King moves (always generated, even in double check)
        targets = iand(king_attacks(ksq), not(b%occ(us)))
        do while (targets /= 0_int64)
            to_sq = trailz(targets)
            targets = iand(targets, targets - 1_int64)
            if (attackers_to(b, to_sq, them, occ_no_king) == 0_int64) then
                n_moves = n_moves + 1
                moves(n_moves) = pack_move(ksq, to_sq, 0, FLAG_NONE)
            end if
        end do

        if (n_check >= 2) return

        ! Compute pinned pieces of 'us'
        opp_rq = ior(b%bb(ROOK, them), b%bb(QUEEN, them))
        opp_bq = ior(b%bb(BISHOP, them), b%bb(QUEEN, them))
        pinners = ior(iand(rook_attacks(ksq, 0_int64), opp_rq), &
                      iand(bishop_attacks(ksq, 0_int64), opp_bq))
        pinned = 0_int64
        do while (pinners /= 0_int64)
            psq = trailz(pinners)
            pinners = iand(pinners, pinners - 1_int64)
            btw = iand(between_bb(ksq, psq), occ_all)
            if (btw /= 0_int64 .and. iand(btw, btw - 1_int64) == 0_int64) then
                if (iand(btw, b%occ(us)) /= 0_int64) pinned = ior(pinned, btw)
            end if
        end do

        if (n_check == 1) then
            csq = trailz(checkers)
            evasion_mask = ior(between_bb(ksq, csq), checkers)
        else
            evasion_mask = BB_FULL
            ! Castling (only when not in check)
            if (us == WHITE) then
                if (iand(b%castle, CASTLE_WK) /= 0) then
                    if (iand(occ_all, ior(ibset(0_int64, 5), ibset(0_int64, 6))) == 0_int64) then
                        if (attackers_to(b, 5, BLACK, occ_all) == 0_int64 .and. &
                            attackers_to(b, 6, BLACK, occ_all) == 0_int64) then
                            n_moves = n_moves + 1
                            moves(n_moves) = pack_move(4, 6, 0, FLAG_CASTLE)
                        end if
                    end if
                end if
                if (iand(b%castle, CASTLE_WQ) /= 0) then
                    if (iand(occ_all, ior(ibset(0_int64, 1), ior(ibset(0_int64, 2), ibset(0_int64, 3)))) == 0_int64) then
                        if (attackers_to(b, 3, BLACK, occ_all) == 0_int64 .and. &
                            attackers_to(b, 2, BLACK, occ_all) == 0_int64) then
                            n_moves = n_moves + 1
                            moves(n_moves) = pack_move(4, 2, 0, FLAG_CASTLE)
                        end if
                    end if
                end if
            else
                if (iand(b%castle, CASTLE_BK) /= 0) then
                    if (iand(occ_all, ior(ibset(0_int64, 61), ibset(0_int64, 62))) == 0_int64) then
                        if (attackers_to(b, 61, WHITE, occ_all) == 0_int64 .and. &
                            attackers_to(b, 62, WHITE, occ_all) == 0_int64) then
                            n_moves = n_moves + 1
                            moves(n_moves) = pack_move(60, 62, 0, FLAG_CASTLE)
                        end if
                    end if
                end if
                if (iand(b%castle, CASTLE_BQ) /= 0) then
                    if (iand(occ_all, ior(ibset(0_int64, 57), ior(ibset(0_int64, 58), ibset(0_int64, 59)))) == 0_int64) then
                        if (attackers_to(b, 59, WHITE, occ_all) == 0_int64 .and. &
                            attackers_to(b, 58, WHITE, occ_all) == 0_int64) then
                            n_moves = n_moves + 1
                            moves(n_moves) = pack_move(60, 58, 0, FLAG_CASTLE)
                        end if
                    end if
                end if
            end if
        end if

        ! Pawns
        pawns = b%bb(PAWN, us)
        if (n_check == 1) pawns = iand(pawns, not(pinned))
        mask_a = not(FILE_MASK(0))
        mask_h = not(FILE_MASK(7))

        if (us == WHITE) then
            promo_rank = RANK_MASK(7)
            push1 = iand(ishft(pawns, 8), not(occ_all))
            push2 = iand(ishft(iand(push1, RANK_MASK(2)), 8), not(occ_all))
            push1 = iand(push1, evasion_mask)
            push2 = iand(push2, evasion_mask)

            cap_l = iand(ishft(iand(pawns, mask_a), 7), iand(b%occ(BLACK), evasion_mask))
            cap_r = iand(ishft(iand(pawns, mask_h), 9), iand(b%occ(BLACK), evasion_mask))

            do while (push1 /= 0_int64)
                to_sq = trailz(push1)
                push1 = iand(push1, push1 - 1_int64)
                from_sq = to_sq - 8
                if (btest(pinned, from_sq) .and. .not. btest(line_bb(ksq, from_sq), to_sq)) cycle
                if (btest(promo_rank, to_sq)) then
                    call emit_promotions(from_sq, to_sq, moves, n_moves)
                else
                    n_moves = n_moves + 1
                    moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
                end if
            end do

            do while (push2 /= 0_int64)
                to_sq = trailz(push2)
                push2 = iand(push2, push2 - 1_int64)
                from_sq = to_sq - 16
                if (btest(pinned, from_sq) .and. .not. btest(line_bb(ksq, from_sq), to_sq)) cycle
                n_moves = n_moves + 1
                moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
            end do

            do while (cap_l /= 0_int64)
                to_sq = trailz(cap_l)
                cap_l = iand(cap_l, cap_l - 1_int64)
                from_sq = to_sq - 7
                if (btest(pinned, from_sq) .and. .not. btest(line_bb(ksq, from_sq), to_sq)) cycle
                if (btest(promo_rank, to_sq)) then
                    call emit_promotions(from_sq, to_sq, moves, n_moves)
                else
                    n_moves = n_moves + 1
                    moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
                end if
            end do

            do while (cap_r /= 0_int64)
                to_sq = trailz(cap_r)
                cap_r = iand(cap_r, cap_r - 1_int64)
                from_sq = to_sq - 9
                if (btest(pinned, from_sq) .and. .not. btest(line_bb(ksq, from_sq), to_sq)) cycle
                if (btest(promo_rank, to_sq)) then
                    call emit_promotions(from_sq, to_sq, moves, n_moves)
                else
                    n_moves = n_moves + 1
                    moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
                end if
            end do
        else
            promo_rank = RANK_MASK(0)
            push1 = iand(ishft(pawns, -8), not(occ_all))
            push2 = iand(ishft(iand(push1, RANK_MASK(5)), -8), not(occ_all))
            push1 = iand(push1, evasion_mask)
            push2 = iand(push2, evasion_mask)

            cap_l = iand(ishft(iand(pawns, mask_a), -9), iand(b%occ(WHITE), evasion_mask))
            cap_r = iand(ishft(iand(pawns, mask_h), -7), iand(b%occ(WHITE), evasion_mask))

            do while (push1 /= 0_int64)
                to_sq = trailz(push1)
                push1 = iand(push1, push1 - 1_int64)
                from_sq = to_sq + 8
                if (btest(pinned, from_sq) .and. .not. btest(line_bb(ksq, from_sq), to_sq)) cycle
                if (btest(promo_rank, to_sq)) then
                    call emit_promotions(from_sq, to_sq, moves, n_moves)
                else
                    n_moves = n_moves + 1
                    moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
                end if
            end do

            do while (push2 /= 0_int64)
                to_sq = trailz(push2)
                push2 = iand(push2, push2 - 1_int64)
                from_sq = to_sq + 16
                if (btest(pinned, from_sq) .and. .not. btest(line_bb(ksq, from_sq), to_sq)) cycle
                n_moves = n_moves + 1
                moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
            end do

            do while (cap_l /= 0_int64)
                to_sq = trailz(cap_l)
                cap_l = iand(cap_l, cap_l - 1_int64)
                from_sq = to_sq + 9
                if (btest(pinned, from_sq) .and. .not. btest(line_bb(ksq, from_sq), to_sq)) cycle
                if (btest(promo_rank, to_sq)) then
                    call emit_promotions(from_sq, to_sq, moves, n_moves)
                else
                    n_moves = n_moves + 1
                    moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
                end if
            end do

            do while (cap_r /= 0_int64)
                to_sq = trailz(cap_r)
                cap_r = iand(cap_r, cap_r - 1_int64)
                from_sq = to_sq + 7
                if (btest(pinned, from_sq) .and. .not. btest(line_bb(ksq, from_sq), to_sq)) cycle
                if (btest(promo_rank, to_sq)) then
                    call emit_promotions(from_sq, to_sq, moves, n_moves)
                else
                    n_moves = n_moves + 1
                    moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
                end if
            end do
        end if

        ! En passant (use all us pawns; is_ep_legal checks pins and checks accurately)
        if (b%ep_sq >= 0) then
            ep_cands = iand(b%bb(PAWN, us), pawn_attacks(b%ep_sq, them))
            do while (ep_cands /= 0_int64)
                from_sq = trailz(ep_cands)
                ep_cands = iand(ep_cands, ep_cands - 1_int64)
                if (is_ep_legal(b, from_sq, b%ep_sq)) then
                    n_moves = n_moves + 1
                    moves(n_moves) = pack_move(from_sq, b%ep_sq, 0, FLAG_EP)
                end if
            end do
        end if

        valid_dst = iand(not(b%occ(us)), evasion_mask)

        ! Knights (pinned knights can never move)
        pieces = iand(b%bb(KNIGHT, us), not(pinned))
        do while (pieces /= 0_int64)
            from_sq = trailz(pieces)
            pieces = iand(pieces, pieces - 1_int64)
            targets = iand(knight_attacks(from_sq), valid_dst)
            do while (targets /= 0_int64)
                to_sq = trailz(targets)
                targets = iand(targets, targets - 1_int64)
                n_moves = n_moves + 1
                moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
            end do
        end do

        ! Bishops
        pieces = b%bb(BISHOP, us)
        if (n_check == 1) pieces = iand(pieces, not(pinned))
        do while (pieces /= 0_int64)
            from_sq = trailz(pieces)
            pieces = iand(pieces, pieces - 1_int64)
            targets = iand(bishop_attacks(from_sq, occ_all), valid_dst)
            if (btest(pinned, from_sq)) targets = iand(targets, line_bb(ksq, from_sq))
            do while (targets /= 0_int64)
                to_sq = trailz(targets)
                targets = iand(targets, targets - 1_int64)
                n_moves = n_moves + 1
                moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
            end do
        end do

        ! Rooks
        pieces = b%bb(ROOK, us)
        if (n_check == 1) pieces = iand(pieces, not(pinned))
        do while (pieces /= 0_int64)
            from_sq = trailz(pieces)
            pieces = iand(pieces, pieces - 1_int64)
            targets = iand(rook_attacks(from_sq, occ_all), valid_dst)
            if (btest(pinned, from_sq)) targets = iand(targets, line_bb(ksq, from_sq))
            do while (targets /= 0_int64)
                to_sq = trailz(targets)
                targets = iand(targets, targets - 1_int64)
                n_moves = n_moves + 1
                moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
            end do
        end do

        ! Queens
        pieces = b%bb(QUEEN, us)
        if (n_check == 1) pieces = iand(pieces, not(pinned))
        do while (pieces /= 0_int64)
            from_sq = trailz(pieces)
            pieces = iand(pieces, pieces - 1_int64)
            targets = iand(queen_attacks(from_sq, occ_all), valid_dst)
            if (btest(pinned, from_sq)) targets = iand(targets, line_bb(ksq, from_sq))
            do while (targets /= 0_int64)
                to_sq = trailz(targets)
                targets = iand(targets, targets - 1_int64)
                n_moves = n_moves + 1
                moves(n_moves) = pack_move(from_sq, to_sq, 0, FLAG_NONE)
            end do
        end do
    end subroutine generate_legal_moves

    subroutine make_move(b, mv)
        type(Board), intent(inout) :: b
        integer(int32), intent(in) :: mv
        integer(int32) :: us, them, from_sq, to_sq, promo, flag, piece, cap, cap_sq
        integer(int32) :: r_from, r_to, next_ply
        integer(int64) :: h

        us = b%turn
        them = 1 - us
        from_sq = mv_from(mv)
        to_sq = mv_to(mv)
        promo = mv_promo(mv)
        flag = mv_flag(mv)
        piece = int(b%piece_on(from_sq), int32)

        next_ply = b%ply + 1
        if (next_ply > MAX_HIST) then
            error stop "make_move: MAX_HIST exceeded"
        end if
        b%move_hist(next_ply) = mv
        b%undo_castle(next_ply) = int(b%castle, int8)
        b%undo_ep(next_ply) = int(b%ep_sq, int8)
        b%undo_halfmove(next_ply) = int(b%halfmove, int16)

        h = b%hash
        h = ieor(h, zobrist_castle(b%castle))

        cap = 0
        if (flag == FLAG_EP) then
            if (us == WHITE) then
                cap_sq = to_sq - 8
            else
                cap_sq = to_sq + 8
            end if
            cap = PAWN
            b%bb(PAWN, them) = ibclr(b%bb(PAWN, them), cap_sq)
            b%occ(them) = ibclr(b%occ(them), cap_sq)
            b%piece_on(cap_sq) = 0_int8
            h = ieor(h, zobrist_piece(cap_sq, PAWN, them))
        else
            cap = int(b%piece_on(to_sq), int32)
            if (cap /= 0) then
                b%bb(cap, them) = ibclr(b%bb(cap, them), to_sq)
                b%occ(them) = ibclr(b%occ(them), to_sq)
                h = ieor(h, zobrist_piece(to_sq, cap, them))
            end if
        end if
        b%undo_cap(next_ply) = int(cap, int8)

        ! Move piece from_sq -> to_sq
        b%bb(piece, us) = ibclr(b%bb(piece, us), from_sq)
        b%occ(us) = ibclr(b%occ(us), from_sq)
        b%piece_on(from_sq) = 0_int8
        h = ieor(h, zobrist_piece(from_sq, piece, us))

        if (promo /= 0) then
            b%bb(promo, us) = ibset(b%bb(promo, us), to_sq)
            b%occ(us) = ibset(b%occ(us), to_sq)
            b%piece_on(to_sq) = int(promo, int8)
            h = ieor(h, zobrist_piece(to_sq, promo, us))
        else
            b%bb(piece, us) = ibset(b%bb(piece, us), to_sq)
            b%occ(us) = ibset(b%occ(us), to_sq)
            b%piece_on(to_sq) = int(piece, int8)
            h = ieor(h, zobrist_piece(to_sq, piece, us))
        end if

        if (flag == FLAG_CASTLE) then
            select case (to_sq)
            case (6);  r_from = 7;  r_to = 5
            case (2);  r_from = 0;  r_to = 3
            case (62); r_from = 63; r_to = 61
            case default; r_from = 56; r_to = 59
            end select
            b%bb(ROOK, us) = ibclr(b%bb(ROOK, us), r_from)
            b%bb(ROOK, us) = ibset(b%bb(ROOK, us), r_to)
            b%occ(us) = ibclr(b%occ(us), r_from)
            b%occ(us) = ibset(b%occ(us), r_to)
            b%piece_on(r_from) = 0_int8
            b%piece_on(r_to) = int(ROOK, int8)
            h = ieor(h, ieor(zobrist_piece(r_from, ROOK, us), zobrist_piece(r_to, ROOK, us)))
        end if

        b%castle = iand(b%castle, iand(castle_mask(from_sq), castle_mask(to_sq)))
        h = ieor(h, zobrist_castle(b%castle))

        if (piece == PAWN .and. abs(to_sq - from_sq) == 16) then
            b%ep_sq = (from_sq + to_sq) / 2
        else
            b%ep_sq = -1
        end if

        if (piece == PAWN .or. cap /= 0) then
            b%halfmove = 0
        else
            b%halfmove = b%halfmove + 1
        end if

        b%turn = them
        b%hash = ieor(h, zobrist_turn)
        b%ply = next_ply
        b%hash_hist(next_ply) = pos_key(b)
    end subroutine make_move

    subroutine unmake_move(b)
        type(Board), intent(inout) :: b
        integer(int32) :: cur_ply, mv, us, them, from_sq, to_sq, promo, flag, piece, cap, cap_sq
        integer(int32) :: r_from, r_to
        integer(int64) :: h

        cur_ply = b%ply
        mv = b%move_hist(cur_ply)
        them = b%turn
        us = 1 - them
        from_sq = mv_from(mv)
        to_sq = mv_to(mv)
        promo = mv_promo(mv)
        flag = mv_flag(mv)

        h = ieor(b%hash, zobrist_turn)
        h = ieor(h, zobrist_castle(b%castle))

        if (flag == FLAG_CASTLE) then
            select case (to_sq)
            case (6);  r_from = 7;  r_to = 5
            case (2);  r_from = 0;  r_to = 3
            case (62); r_from = 63; r_to = 61
            case default; r_from = 56; r_to = 59
            end select
            b%bb(ROOK, us) = ibclr(b%bb(ROOK, us), r_to)
            b%bb(ROOK, us) = ibset(b%bb(ROOK, us), r_from)
            b%occ(us) = ibclr(b%occ(us), r_to)
            b%occ(us) = ibset(b%occ(us), r_from)
            b%piece_on(r_to) = 0_int8
            b%piece_on(r_from) = int(ROOK, int8)
            h = ieor(h, ieor(zobrist_piece(r_from, ROOK, us), zobrist_piece(r_to, ROOK, us)))
        end if

        if (promo /= 0) then
            piece = PAWN
            b%bb(promo, us) = ibclr(b%bb(promo, us), to_sq)
            h = ieor(h, zobrist_piece(to_sq, promo, us))
        else
            piece = int(b%piece_on(to_sq), int32)
            b%bb(piece, us) = ibclr(b%bb(piece, us), to_sq)
            h = ieor(h, zobrist_piece(to_sq, piece, us))
        end if
        b%occ(us) = ibclr(b%occ(us), to_sq)
        b%piece_on(to_sq) = 0_int8

        b%bb(piece, us) = ibset(b%bb(piece, us), from_sq)
        b%occ(us) = ibset(b%occ(us), from_sq)
        b%piece_on(from_sq) = int(piece, int8)
        h = ieor(h, zobrist_piece(from_sq, piece, us))

        cap = int(b%undo_cap(cur_ply), int32)
        if (flag == FLAG_EP) then
            if (us == WHITE) then
                cap_sq = to_sq - 8
            else
                cap_sq = to_sq + 8
            end if
            b%bb(PAWN, them) = ibset(b%bb(PAWN, them), cap_sq)
            b%occ(them) = ibset(b%occ(them), cap_sq)
            b%piece_on(cap_sq) = int(PAWN, int8)
            h = ieor(h, zobrist_piece(cap_sq, PAWN, them))
        else if (cap /= 0) then
            b%bb(cap, them) = ibset(b%bb(cap, them), to_sq)
            b%occ(them) = ibset(b%occ(them), to_sq)
            b%piece_on(to_sq) = int(cap, int8)
            h = ieor(h, zobrist_piece(to_sq, cap, them))
        end if

        b%castle = int(b%undo_castle(cur_ply), int32)
        b%ep_sq = int(b%undo_ep(cur_ply), int32)
        b%halfmove = int(b%undo_halfmove(cur_ply), int32)
        b%turn = us
        b%hash = ieor(h, zobrist_castle(b%castle))
        b%ply = cur_ply - 1
    end subroutine unmake_move

    pure integer(int32) function count_occurrences(b)
        type(Board), intent(in) :: b
        integer(int64) :: k
        integer(int32) :: lo, idx, cnt

        k = b%hash_hist(b%ply)
        lo = max(0, b%ply - b%halfmove)
        cnt = 1
        do idx = b%ply - 2, lo, -2
            if (b%hash_hist(idx) == k) then
                cnt = cnt + 1
                if (cnt >= 3) exit
            end if
        end do
        count_occurrences = cnt
    end function count_occurrences

    pure logical function has_insufficient_material(b, color)
        type(Board), intent(in) :: b
        integer(int32), intent(in) :: color
        integer(int32) :: opp
        integer(int64) :: all_bishops
        logical :: same_color

        opp = 1 - color
        if (iand(b%occ(color), ior(b%bb(PAWN, color), ior(b%bb(ROOK, color), b%bb(QUEEN, color)))) /= 0_int64) then
            has_insufficient_material = .false.
            return
        end if

        if (iand(b%occ(color), b%bb(KNIGHT, color)) /= 0_int64) then
            has_insufficient_material = (popcnt(b%occ(color)) <= 2) .and. &
                (iand(b%occ(opp), iand(not(b%bb(KING, opp)), not(b%bb(QUEEN, opp)))) == 0_int64)
            return
        end if

        if (iand(b%occ(color), b%bb(BISHOP, color)) /= 0_int64) then
            all_bishops = ior(b%bb(BISHOP, WHITE), b%bb(BISHOP, BLACK))
            same_color = (iand(all_bishops, BB_DARK_SQUARES) == 0_int64) .or. &
                         (iand(all_bishops, BB_LIGHT_SQUARES) == 0_int64)
            has_insufficient_material = same_color .and. &
                (ior(b%bb(PAWN, WHITE), b%bb(PAWN, BLACK)) == 0_int64) .and. &
                (ior(b%bb(KNIGHT, WHITE), b%bb(KNIGHT, BLACK)) == 0_int64)
            return
        end if

        has_insufficient_material = .true.
    end function has_insufficient_material

    pure logical function is_insufficient_material(b)
        type(Board), intent(in) :: b
        is_insufficient_material = has_insufficient_material(b, WHITE) .and. &
                                   has_insufficient_material(b, BLACK)
    end function is_insufficient_material

    pure subroutine terminal_value(b, occurrences, n_moves, is_term, val)
        type(Board), intent(in) :: b
        integer(int32), intent(in) :: occurrences, n_moves
        logical, intent(out) :: is_term
        real, intent(out) :: val

        if (n_moves == 0) then
            is_term = .true.
            if (checkers_mask(b) /= 0_int64) then
                val = -1.0
            else
                val = 0.0
            end if
            return
        end if
        if (occurrences >= 3 .or. b%halfmove >= 100 .or. is_insufficient_material(b)) then
            is_term = .true.
            val = 0.0
            return
        end if
        is_term = .false.
        val = 0.0
    end subroutine terminal_value

    pure integer(int16) function move_to_action_id(turn, ksq, mv)
        integer(int32), intent(in) :: turn, ksq, mv
        integer(int32) :: a, b_sq, promo, flip

        a = mv_from(mv)
        b_sq = mv_to(mv)
        promo = mv_promo(mv)
        if (a == ksq .and. abs(b_sq - a) == 2) then
            if (b_sq > a) then
                b_sq = a + 3
            else
                b_sq = a - 4
            end if
        end if
        if (turn == WHITE) then
            flip = 0
        else
            flip = 56
        end if
        move_to_action_id = action_index(ieor(a, flip), ieor(b_sq, flip), promo)
    end function move_to_action_id

    pure subroutine fill_move_ids(b, moves, n_moves, ids)
        type(Board), intent(in) :: b
        integer(int32), intent(in) :: moves(:), n_moves
        integer(int16), intent(out) :: ids(:)
        integer(int32) :: ksq, i

        ksq = trailz(b%bb(KING, b%turn))
        do i = 1, n_moves
            ids(i) = move_to_action_id(b%turn, ksq, moves(i))
        end do
    end subroutine fill_move_ids

    subroutine encode_board(b, occurrences, state_out)
        type(Board), intent(in) :: b
        integer(int32), intent(in) :: occurrences
        integer(int8), intent(out) :: state_out(STATE_BYTES)

        integer(int64) :: masks(40)
        integer(int8)  :: scalars(12)
        integer(int32) :: own, opp, p, i, flip, hist_idx, mv, from_sq, to_sq
        integer(int32) :: own_cnt(6), opp_cnt(6)
        integer(int64) :: all_bishops

        own = b%turn
        opp = 1 - own
        if (own == WHITE) then
            flip = 0
        else
            flip = 56
        end if

        do p = 1, 6
            masks(p) = b%bb(p, own)
            masks(6 + p) = b%bb(p, opp)
            own_cnt(p) = popcnt(masks(p))
            opp_cnt(p) = popcnt(masks(6 + p))
        end do

        if (own == WHITE) then
            if (iand(b%castle, CASTLE_WK) /= 0) then; masks(13) = BB_FULL; else; masks(13) = 0_int64; end if
            if (iand(b%castle, CASTLE_WQ) /= 0) then; masks(14) = BB_FULL; else; masks(14) = 0_int64; end if
            if (iand(b%castle, CASTLE_BK) /= 0) then; masks(15) = BB_FULL; else; masks(15) = 0_int64; end if
            if (iand(b%castle, CASTLE_BQ) /= 0) then; masks(16) = BB_FULL; else; masks(16) = 0_int64; end if
        else
            if (iand(b%castle, CASTLE_BK) /= 0) then; masks(13) = BB_FULL; else; masks(13) = 0_int64; end if
            if (iand(b%castle, CASTLE_BQ) /= 0) then; masks(14) = BB_FULL; else; masks(14) = 0_int64; end if
            if (iand(b%castle, CASTLE_WK) /= 0) then; masks(15) = BB_FULL; else; masks(15) = 0_int64; end if
            if (iand(b%castle, CASTLE_WQ) /= 0) then; masks(16) = BB_FULL; else; masks(16) = 0_int64; end if
        end if

        masks(17) = b%occ(own)
        masks(18) = b%occ(opp)
        masks(19) = checkers_mask(b)
        if (b%ep_sq < 0) then
            masks(20) = 0_int64
        else
            masks(20) = ishft(1_int64, b%ep_sq)
        end if

        if (own == BLACK) then
            do i = 1, 20
                masks(i) = flip_vertical(masks(i))
            end do
        end if

        if (occurrences >= 2) then; masks(21) = BB_FULL; else; masks(21) = 0_int64; end if
        if (occurrences >= 3) then; masks(22) = BB_FULL; else; masks(22) = 0_int64; end if

        masks(23:38) = 0_int64
        i = 23
        do hist_idx = b%ply, max(1, b%ply - 7), -1
            mv = b%move_hist(hist_idx)
            from_sq = ieor(mv_from(mv), flip)
            to_sq = ieor(mv_to(mv), flip)
            masks(i) = ibset(0_int64, from_sq)
            masks(i + 1) = ibset(0_int64, to_sq)
            i = i + 2
        end do

        masks(39) = BB_DARK_SQUARES
        all_bishops = ior(b%bb(BISHOP, WHITE), b%bb(BISHOP, BLACK))
        if (own_cnt(BISHOP) == 1 .and. opp_cnt(BISHOP) == 1 .and. &
            popcnt(iand(all_bishops, BB_DARK_SQUARES)) == 1) then
            masks(40) = BB_FULL
        else
            masks(40) = 0_int64
        end if

        do p = 1, 6
            scalars(p) = int(own_cnt(p) - opp_cnt(p), int8)
        end do
        scalars(7) = int(min(100, b%halfmove), int8)
        do p = 1, 5
            scalars(7 + p) = int(own_cnt(p), int8)
        end do

        state_out(1:320) = transfer(masks, state_out(1:320))
        state_out(321:332) = scalars
    end subroutine encode_board

    subroutine unpack_single_state_nhwc(packed, out_nhwc)
        integer(int8), intent(in) :: packed(STATE_BYTES)
        integer(int8), intent(out) :: out_nhwc(64, 8, 8)

        integer(int64) :: masks(40), w
        integer(int32) :: m, sq, rk, fl
        integer(int8)  :: c13, c14, c15, c16, c21, c22, c40

        out_nhwc = 0_int8
        masks = transfer(packed(1:320), masks)

        ! Only bit-scatter sparse piece/occupancy/check/ep/history planes.
        do m = 1, 12
            w = masks(m)
            do while (w /= 0_int64)
                sq = trailz(w)
                w = iand(w, w - 1_int64)
                out_nhwc(m, iand(sq, 7) + 1, ishft(sq, -3) + 1) = 1_int8
            end do
        end do
        do m = 17, 20
            w = masks(m)
            do while (w /= 0_int64)
                sq = trailz(w)
                w = iand(w, w - 1_int64)
                out_nhwc(m, iand(sq, 7) + 1, ishft(sq, -3) + 1) = 1_int8
            end do
        end do
        do m = 23, 38
            w = masks(m)
            do while (w /= 0_int64)
                sq = trailz(w)
                w = iand(w, w - 1_int64)
                out_nhwc(m, iand(sq, 7) + 1, ishft(sq, -3) + 1) = 1_int8
            end do
        end do

        ! Fill constant full-board planes (13-16, 21-22, 40), checkerboard (39), and scalars (41-52).
        c13 = merge(1_int8, 0_int8, masks(13) /= 0_int64)
        c14 = merge(1_int8, 0_int8, masks(14) /= 0_int64)
        c15 = merge(1_int8, 0_int8, masks(15) /= 0_int64)
        c16 = merge(1_int8, 0_int8, masks(16) /= 0_int64)
        c21 = merge(1_int8, 0_int8, masks(21) /= 0_int64)
        c22 = merge(1_int8, 0_int8, masks(22) /= 0_int64)
        c40 = merge(1_int8, 0_int8, masks(40) /= 0_int64)
        do rk = 1, 8
            do fl = 1, 8
                sq = (rk - 1) * 8 + (fl - 1)
                out_nhwc(13, fl, rk) = c13
                out_nhwc(14, fl, rk) = c14
                out_nhwc(15, fl, rk) = c15
                out_nhwc(16, fl, rk) = c16
                out_nhwc(21, fl, rk) = c21
                out_nhwc(22, fl, rk) = c22
                out_nhwc(39, fl, rk) = int(iand(ishft(masks(39), -sq), 1_int64), int8)
                out_nhwc(40, fl, rk) = c40
                out_nhwc(41:52, fl, rk) = packed(321:332)
            end do
        end do
    end subroutine unpack_single_state_nhwc

    subroutine unpack_states_nhwc(n, packed, out_nhwc)
        integer(int32), intent(in) :: n
        integer(int8), intent(in) :: packed(STATE_BYTES, n)
        integer(int8), intent(out) :: out_nhwc(64, 8, 8, n)
        integer(int32) :: b

        if (n <= 0) return
        !$omp parallel do if(n >= 16) num_threads(4) schedule(static) private(b)
        do b = 1, n
            call unpack_single_state_nhwc(packed(:, b), out_nhwc(:, :, :, b))
        end do
        !$omp end parallel do
    end subroutine unpack_states_nhwc

    recursive integer(int64) function perft(b, depth) result(nodes)
        type(Board), intent(inout) :: b
        integer(int32), intent(in) :: depth
        integer(int32) :: moves(MAX_LEGAL), n_moves, i

        if (depth == 0) then
            nodes = 1_int64
            return
        end if
        call generate_legal_moves(b, moves, n_moves)
        if (depth == 1) then
            nodes = int(n_moves, int64)
            return
        end if
        nodes = 0_int64
        do i = 1, n_moves
            call make_move(b, moves(i))
            nodes = nodes + perft(b, depth - 1)
            call unmake_move(b)
        end do
    end function perft

end module bitboard_engine

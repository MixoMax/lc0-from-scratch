module precomputed_attack_tables
    use iso_fortran_env, only: int8, int16, int32, int64
    use bb_magic, only: init_magic_tables, rook_attacks, bishop_attacks
    implicit none
    private

    public :: init_attack_tables
    public :: flip_vertical

    integer(int32), parameter, public :: WHITE = 0, BLACK = 1
    integer(int32), parameter, public :: PAWN = 1, KNIGHT = 2, BISHOP = 3, ROOK = 4, QUEEN = 5, KING = 6
    integer(int32), parameter, public :: N_ACTIONS = 1880
    integer(int32), parameter, public :: MAX_LEGAL = 256
    integer(int32), parameter, public :: STATE_BYTES = 332

    integer(int32), parameter, public :: CASTLE_WK = 1, CASTLE_WQ = 2, CASTLE_BK = 4, CASTLE_BQ = 8

    integer(int64), parameter, public :: BB_FULL = -1_int64
    integer(int64), parameter, public :: BB_LIGHT_SQUARES = int(z'55AA55AA55AA55AA', int64)
    integer(int64), parameter, public :: BB_DARK_SQUARES = not(BB_LIGHT_SQUARES)

    integer(int64), public, protected :: FILE_MASK(0:7)
    integer(int64), public, protected :: RANK_MASK(0:7)
    integer(int64), public, protected :: knight_attacks(0:63)
    integer(int64), public, protected :: king_attacks(0:63)
    integer(int64), public, protected :: pawn_attacks(0:63, 0:1)
    integer(int64), public, protected :: between_bb(0:63, 0:63)
    integer(int64), public, protected :: line_bb(0:63, 0:63)
    integer(int32), public, protected :: castle_mask(0:63)

    integer(int64), public, protected :: zobrist_piece(0:63, 1:6, 0:1)
    integer(int64), public, protected :: zobrist_castle(0:15)
    integer(int64), public, protected :: zobrist_ep(0:63)
    integer(int64), public, protected :: zobrist_turn

    integer(int16), public, protected :: action_index(0:63, 0:63, 0:5)

    logical, save :: tables_initialized = .false.

contains

    subroutine init_attack_tables()
        integer(int32) :: sq, sq2, rk, fl, dr, df, nr, nf, p, c, idx
        integer(int64) :: m, rng_state

        if (tables_initialized) return

        call init_magic_tables()

        do fl = 0, 7
            m = 0_int64
            do rk = 0, 7
                m = ibset(m, rk * 8 + fl)
            end do
            FILE_MASK(fl) = m
        end do

        do rk = 0, 7
            RANK_MASK(rk) = ishft(int(z'FF', int64), rk * 8)
        end do

        do sq = 0, 63
            rk = sq / 8
            fl = mod(sq, 8)

            m = 0_int64
            do dr = -2, 2
                do df = -2, 2
                    if (abs(dr) * abs(df) == 2) then
                        nr = rk + dr
                        nf = fl + df
                        if (nr >= 0 .and. nr <= 7 .and. nf >= 0 .and. nf <= 7) then
                            m = ibset(m, nr * 8 + nf)
                        end if
                    end if
                end do
            end do
            knight_attacks(sq) = m

            m = 0_int64
            do dr = -1, 1
                do df = -1, 1
                    if (dr /= 0 .or. df /= 0) then
                        nr = rk + dr
                        nf = fl + df
                        if (nr >= 0 .and. nr <= 7 .and. nf >= 0 .and. nf <= 7) then
                            m = ibset(m, nr * 8 + nf)
                        end if
                    end if
                end do
            end do
            king_attacks(sq) = m

            ! White pawn attacks
            m = 0_int64
            if (rk < 7) then
                if (fl > 0) m = ibset(m, (rk + 1) * 8 + fl - 1)
                if (fl < 7) m = ibset(m, (rk + 1) * 8 + fl + 1)
            end if
            pawn_attacks(sq, WHITE) = m

            ! Black pawn attacks
            m = 0_int64
            if (rk > 0) then
                if (fl > 0) m = ibset(m, (rk - 1) * 8 + fl - 1)
                if (fl < 7) m = ibset(m, (rk - 1) * 8 + fl + 1)
            end if
            pawn_attacks(sq, BLACK) = m
        end do

        between_bb = 0_int64
        line_bb = 0_int64
        do sq = 0, 63
            do sq2 = 0, 63
                if (sq == sq2) cycle
                if (btest(rook_attacks(sq, 0_int64), sq2)) then
                    line_bb(sq, sq2) = iand(ior(rook_attacks(sq, 0_int64), ibset(0_int64, sq)), &
                                            ior(rook_attacks(sq2, 0_int64), ibset(0_int64, sq2)))
                    between_bb(sq, sq2) = iand(rook_attacks(sq, ibset(0_int64, sq2)), &
                                               rook_attacks(sq2, ibset(0_int64, sq)))
                else if (btest(bishop_attacks(sq, 0_int64), sq2)) then
                    line_bb(sq, sq2) = iand(ior(bishop_attacks(sq, 0_int64), ibset(0_int64, sq)), &
                                            ior(bishop_attacks(sq2, 0_int64), ibset(0_int64, sq2)))
                    between_bb(sq, sq2) = iand(bishop_attacks(sq, ibset(0_int64, sq2)), &
                                               bishop_attacks(sq2, ibset(0_int64, sq)))
                end if
            end do
        end do

        castle_mask = 15
        castle_mask(0)  = iand(castle_mask(0),  not(CASTLE_WQ))
        castle_mask(4)  = iand(castle_mask(4),  not(ior(CASTLE_WK, CASTLE_WQ)))
        castle_mask(7)  = iand(castle_mask(7),  not(CASTLE_WK))
        castle_mask(56) = iand(castle_mask(56), not(CASTLE_BQ))
        castle_mask(60) = iand(castle_mask(60), not(ior(CASTLE_BK, CASTLE_BQ)))
        castle_mask(63) = iand(castle_mask(63), not(CASTLE_BK))

        ! Build exact action_index table matching encoding.py:action_table()
        action_index = -1_int16
        idx = 0
        do sq = 0, 63
            do sq2 = 0, 63
                if (sq == sq2) cycle
                dr = abs(sq / 8 - sq2 / 8)
                df = abs(mod(sq, 8) - mod(sq2, 8))
                if (df == 0 .or. dr == 0 .or. df == dr .or. df * dr == 2) then
                    action_index(sq, sq2, 0) = int(idx, int16)
                    idx = idx + 1
                end if
            end do
        end do
        do sq = 48, 55
            do sq2 = 56, 63
                if (abs(mod(sq, 8) - mod(sq2, 8)) <= 1) then
                    do p = 5, 2, -1
                        action_index(sq, sq2, p) = int(idx, int16)
                        idx = idx + 1
                    end do
                end if
            end do
        end do

        ! Deterministic SplitMix64 Zobrist keys
        rng_state = ior(ishft(int(z'6A09E667', int64), 32), int(z'F3BCC908', int64))
        do c = 0, 1
            do p = 1, 6
                do sq = 0, 63
                    zobrist_piece(sq, p, c) = splitmix64(rng_state)
                end do
            end do
        end do
        zobrist_castle(0) = 0_int64
        do sq = 1, 15
            zobrist_castle(sq) = splitmix64(rng_state)
        end do
        do sq = 0, 63
            zobrist_ep(sq) = splitmix64(rng_state)
        end do
        zobrist_turn = splitmix64(rng_state)

        tables_initialized = .true.
    end subroutine init_attack_tables

    integer(int64) function splitmix64(state)
        integer(int64), intent(inout) :: state
        integer(int64) :: z
        state = state + ior(ishft(int(z'9E3779B9', int64), 32), int(z'7F4A7C15', int64))
        z = state
        z = ieor(z, ishft(z, -30)) * ior(ishft(int(z'BF58476D', int64), 32), int(z'1CE4E5B9', int64))
        z = ieor(z, ishft(z, -27)) * ior(ishft(int(z'94D049BB', int64), 32), int(z'133111EB', int64))
        splitmix64 = ieor(z, ishft(z, -31))
    end function splitmix64

    pure integer(int64) function flip_vertical(v)
        integer(int64), intent(in) :: v
        integer(int64) :: x, m1, m2

        m1 = int(z'00FF00FF00FF00FF', int64)
        m2 = int(z'0000FFFF0000FFFF', int64)
        x = ior(ishft(iand(v, m1), 8), ishft(iand(v, not(m1)), -8))
        x = ior(ishft(iand(x, m2), 16), ishft(iand(x, not(m2)), -16))
        flip_vertical = ior(ishft(x, 32), ishft(x, -32))
    end function flip_vertical

end module precomputed_attack_tables

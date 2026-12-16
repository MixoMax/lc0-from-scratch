module bb_magic
    use iso_fortran_env, only: int32, int64
    implicit none
    private

    public :: init_magic_tables
    public :: rook_attacks, bishop_attacks, queen_attacks

    integer(int64), public, protected :: rook_mask(0:63)
    integer(int64), public, protected :: bishop_mask(0:63)
    integer(int64), public, protected :: rook_magic(0:63)
    integer(int64), public, protected :: bishop_magic(0:63)
    integer(int32), public, protected :: rook_shift(0:63)
    integer(int32), public, protected :: bishop_shift(0:63)
    integer(int32), public, protected :: rook_offset(0:63)
    integer(int32), public, protected :: bishop_offset(0:63)

    integer(int64), allocatable :: rook_table(:)
    integer(int64), allocatable :: bishop_table(:)
    logical, save :: magic_initialized = .false.

contains

    subroutine init_magic_tables()
        integer(int32) :: sq, r_total, b_total
        integer(int32) :: r_bits(0:63), b_bits(0:63)
        integer(int64) :: rng_state

        if (magic_initialized) return

        r_total = 0
        b_total = 0
        do sq = 0, 63
            rook_mask(sq) = make_rook_mask(sq)
            bishop_mask(sq) = make_bishop_mask(sq)
            r_bits(sq) = popcnt(rook_mask(sq))
            b_bits(sq) = popcnt(bishop_mask(sq))
            rook_shift(sq) = 64 - r_bits(sq)
            bishop_shift(sq) = 64 - b_bits(sq)
            rook_offset(sq) = r_total
            bishop_offset(sq) = b_total
            r_total = r_total + ishft(1, r_bits(sq))
            b_total = b_total + ishft(1, b_bits(sq))
        end do

        allocate(rook_table(0:r_total - 1))
        allocate(bishop_table(0:b_total - 1))
        rook_table = 0_int64
        bishop_table = 0_int64

        rng_state = ior(ishft(int(z'12345678', int64), 32), int(z'9ABCDEF0', int64))
        do sq = 0, 63
            call find_square_magic(sq, rook_mask(sq), r_bits(sq), rook_shift(sq), .false., &
                                   rook_magic(sq), rook_table(rook_offset(sq):rook_offset(sq) + ishft(1, r_bits(sq)) - 1), rng_state)
            call find_square_magic(sq, bishop_mask(sq), b_bits(sq), bishop_shift(sq), .true., &
                                   bishop_magic(sq), bishop_table(bishop_offset(sq):bishop_offset(sq) + ishft(1, b_bits(sq)) - 1), rng_state)
        end do

        magic_initialized = .true.
    end subroutine init_magic_tables

    pure integer(int64) function make_rook_mask(sq)
        integer(int32), intent(in) :: sq
        integer(int32) :: rk, fl, r, f
        integer(int64) :: m

        rk = sq / 8
        fl = mod(sq, 8)
        m = 0_int64
        do r = rk + 1, 6
            m = ibset(m, r * 8 + fl)
        end do
        do r = rk - 1, 1, -1
            m = ibset(m, r * 8 + fl)
        end do
        do f = fl + 1, 6
            m = ibset(m, rk * 8 + f)
        end do
        do f = fl - 1, 1, -1
            m = ibset(m, rk * 8 + f)
        end do
        make_rook_mask = m
    end function make_rook_mask

    pure integer(int64) function make_bishop_mask(sq)
        integer(int32), intent(in) :: sq
        integer(int32) :: rk, fl, r, f
        integer(int64) :: m

        rk = sq / 8
        fl = mod(sq, 8)
        m = 0_int64
        r = rk + 1; f = fl + 1
        do while (r <= 6 .and. f <= 6)
            m = ibset(m, r * 8 + f)
            r = r + 1; f = f + 1
        end do
        r = rk + 1; f = fl - 1
        do while (r <= 6 .and. f >= 1)
            m = ibset(m, r * 8 + f)
            r = r + 1; f = f - 1
        end do
        r = rk - 1; f = fl + 1
        do while (r >= 1 .and. f <= 6)
            m = ibset(m, r * 8 + f)
            r = r - 1; f = f + 1
        end do
        r = rk - 1; f = fl - 1
        do while (r >= 1 .and. f >= 1)
            m = ibset(m, r * 8 + f)
            r = r - 1; f = f - 1
        end do
        make_bishop_mask = m
    end function make_bishop_mask

    pure integer(int64) function rook_attacks_slow(sq, occ)
        integer(int32), intent(in) :: sq
        integer(int64), intent(in) :: occ
        integer(int32) :: rk, fl, r, f, s
        integer(int64) :: att

        rk = sq / 8
        fl = mod(sq, 8)
        att = 0_int64
        do r = rk + 1, 7
            s = r * 8 + fl
            att = ibset(att, s)
            if (btest(occ, s)) exit
        end do
        do r = rk - 1, 0, -1
            s = r * 8 + fl
            att = ibset(att, s)
            if (btest(occ, s)) exit
        end do
        do f = fl + 1, 7
            s = rk * 8 + f
            att = ibset(att, s)
            if (btest(occ, s)) exit
        end do
        do f = fl - 1, 0, -1
            s = rk * 8 + f
            att = ibset(att, s)
            if (btest(occ, s)) exit
        end do
        rook_attacks_slow = att
    end function rook_attacks_slow

    pure integer(int64) function bishop_attacks_slow(sq, occ)
        integer(int32), intent(in) :: sq
        integer(int64), intent(in) :: occ
        integer(int32) :: rk, fl, r, f, s
        integer(int64) :: att

        rk = sq / 8
        fl = mod(sq, 8)
        att = 0_int64
        r = rk + 1; f = fl + 1
        do while (r <= 7 .and. f <= 7)
            s = r * 8 + f
            att = ibset(att, s)
            if (btest(occ, s)) exit
            r = r + 1; f = f + 1
        end do
        r = rk + 1; f = fl - 1
        do while (r <= 7 .and. f >= 0)
            s = r * 8 + f
            att = ibset(att, s)
            if (btest(occ, s)) exit
            r = r + 1; f = f - 1
        end do
        r = rk - 1; f = fl + 1
        do while (r >= 0 .and. f <= 7)
            s = r * 8 + f
            att = ibset(att, s)
            if (btest(occ, s)) exit
            r = r - 1; f = f + 1
        end do
        r = rk - 1; f = fl - 1
        do while (r >= 0 .and. f >= 0)
            s = r * 8 + f
            att = ibset(att, s)
            if (btest(occ, s)) exit
            r = r - 1; f = f - 1
        end do
        bishop_attacks_slow = att
    end function bishop_attacks_slow

    integer(int64) function next_u64(state)
        integer(int64), intent(inout) :: state
        state = ieor(state, ishft(state, -12))
        state = ieor(state, ishft(state, 25))
        state = ieor(state, ishft(state, -27))
        next_u64 = state * ior(ishft(int(z'2545F491', int64), 32), int(z'4F6CDD1D', int64))
    end function next_u64

    integer(int64) function random_sparse_magic(state)
        integer(int64), intent(inout) :: state
        integer(int64) :: a, b, c
        a = next_u64(state)
        b = next_u64(state)
        c = next_u64(state)
        random_sparse_magic = iand(a, iand(b, c))
    end function random_sparse_magic

    subroutine find_square_magic(sq, mask, bits, shift, is_bishop, magic_out, table, rng_state)
        integer(int32), intent(in) :: sq, bits, shift
        integer(int64), intent(in) :: mask
        logical, intent(in) :: is_bishop
        integer(int64), intent(out) :: magic_out
        integer(int64), intent(out) :: table(0:)
        integer(int64), intent(inout) :: rng_state

        integer(int32) :: n_occ, i, idx
        integer(int64) :: occs(0:4095), atts(0:4095)
        integer(int32) :: used_epoch(0:4095), epoch
        integer(int64) :: subset, cand, top_mask
        logical :: ok

        n_occ = ishft(1, bits)
        subset = 0_int64
        do i = 0, n_occ - 1
            occs(i) = subset
            if (is_bishop) then
                atts(i) = bishop_attacks_slow(sq, subset)
            else
                atts(i) = rook_attacks_slow(sq, subset)
            end if
            subset = iand(subset - mask, mask)
        end do

        top_mask = ishft(int(z'FF', int64), 56)
        used_epoch = 0
        epoch = 0
        do
            cand = random_sparse_magic(rng_state)
            if (popcnt(iand(mask * cand, top_mask)) < 6) cycle
            epoch = epoch + 1
            if (epoch > 1000000000) then
                used_epoch = 0
                epoch = 1
            end if
            ok = .true.
            do i = 0, n_occ - 1
                idx = int(ishft(occs(i) * cand, -shift), int32)
                if (used_epoch(idx) /= epoch) then
                    used_epoch(idx) = epoch
                    table(idx) = atts(i)
                else if (table(idx) /= atts(i)) then
                    ok = .false.
                    exit
                end if
            end do
            if (ok) then
                magic_out = cand
                return
            end if
        end do
    end subroutine find_square_magic

    pure integer(int64) function rook_attacks(sq, occ)
        integer(int32), intent(in) :: sq
        integer(int64), intent(in) :: occ
        integer(int64) :: o
        integer(int32) :: idx

        o = iand(occ, rook_mask(sq)) * rook_magic(sq)
        idx = int(ishft(o, -rook_shift(sq)), int32)
        rook_attacks = rook_table(rook_offset(sq) + idx)
    end function rook_attacks

    pure integer(int64) function bishop_attacks(sq, occ)
        integer(int32), intent(in) :: sq
        integer(int64), intent(in) :: occ
        integer(int64) :: o
        integer(int32) :: idx

        o = iand(occ, bishop_mask(sq)) * bishop_magic(sq)
        idx = int(ishft(o, -bishop_shift(sq)), int32)
        bishop_attacks = bishop_table(bishop_offset(sq) + idx)
    end function bishop_attacks

    pure integer(int64) function queen_attacks(sq, occ)
        integer(int32), intent(in) :: sq
        integer(int64), intent(in) :: occ

        queen_attacks = ior(rook_attacks(sq, occ), bishop_attacks(sq, occ))
    end function queen_attacks

end module bb_magic

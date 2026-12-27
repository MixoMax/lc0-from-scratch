module bb_nn_v2
    use iso_fortran_env, only: int8, int16, int32, int64, real32
    use precomputed_attack_tables, only: N_ACTIONS, MAX_LEGAL, STATE_BYTES, init_attack_tables
    implicit none
    private

    public :: init_nn_v2_tables
    public :: v2_unpack_and_wino_stem
    public :: v2_stem_epilogue
    public :: v2_mid_block
    public :: v2_end_block
    public :: v2_heads_legal
    public :: v2_heads_full

    integer(int32), parameter :: STEM_C = 52
    integer(int32), parameter :: MAX_C = 512
    integer(int32), parameter :: MAX_SE_C = 512
    integer(int32), parameter :: MAX_HEAD_D = 512
    real(real32),   parameter :: RMS_EPS = 1.0e-6_real32

    integer(int16), save :: action_from(0:N_ACTIONS - 1)
    integer(int16), save :: action_to(0:N_ACTIONS - 1)
    integer(int8),  save :: action_promo_ch(0:N_ACTIONS - 1)
    logical,        save :: nn_v2_tables_initialized = .false.

contains

    subroutine init_nn_v2_tables()
        integer(int32) :: sq, sq2, dr, df, p, idx

        if (nn_v2_tables_initialized) return
        call init_attack_tables()

        idx = 0
        do sq = 0, 63
            do sq2 = 0, 63
                if (sq == sq2) cycle
                dr = abs(sq / 8 - sq2 / 8)
                df = abs(mod(sq, 8) - mod(sq2, 8))
                if (df == 0 .or. dr == 0 .or. df == dr .or. df * dr == 2) then
                    action_from(idx) = int(sq, int16)
                    action_to(idx) = int(sq2, int16)
                    action_promo_ch(idx) = 0_int8
                    idx = idx + 1
                end if
            end do
        end do
        do sq = 48, 55
            do sq2 = 56, 63
                if (abs(mod(sq, 8) - mod(sq2, 8)) <= 1) then
                    do p = 5, 2, -1
                        action_from(idx) = int(sq, int16)
                        action_to(idx) = int(sq2, int16)
                        ! Matches (p - 2) in network.py (0-based 0..3 -> 1-based 1..4)
                        action_promo_ch(idx) = int(p - 1, int8)
                        idx = idx + 1
                    end do
                end if
            end do
        end do

        nn_v2_tables_initialized = .true.
    end subroutine init_nn_v2_tables

    ! Winograd F(4x4, 3x3) forward transform for one 8x8 board (padded to 0:9, 0:9).
    ! Writes 4 tiles directly into V_all(:, t0+1 : t0+4, 1:36) with zero copy-in/out.
    subroutine wino_fwd_board(C, n_tiles, t0, pad, V_all)
        integer(int32), intent(in) :: C, n_tiles, t0
        real(real32),   intent(in) :: pad(C, 0:9, 0:9)
        real(real32),   intent(out) :: V_all(C, n_tiles, 36)

        real(real32) :: tmp(C, 0:5, 0:5)
        real(real32) :: d0, d1, d2, d3, d4, d5, t1, t2, t3, t4
        integer(int32) :: ty, tx, x0, y0, ix, iy, i, tile, p

        do ty = 0, 1
            y0 = ty * 4
            do tx = 0, 1
                x0 = tx * 4
                tile = t0 + ty * 2 + tx + 1

                ! Pass 1: B_T along y (rows 0..5 -> wy 0..5)
                do ix = 0, 5
                    do i = 1, C
                        d0 = pad(i, x0 + ix, y0 + 0)
                        d1 = pad(i, x0 + ix, y0 + 1)
                        d2 = pad(i, x0 + ix, y0 + 2)
                        d3 = pad(i, x0 + ix, y0 + 3)
                        d4 = pad(i, x0 + ix, y0 + 4)
                        d5 = pad(i, x0 + ix, y0 + 5)

                        t1 = d4 - 4.0_real32 * d2
                        t2 = d3 - 4.0_real32 * d1
                        t3 = d4 - d2
                        t4 = 2.0_real32 * (d3 - d1)

                        tmp(i, ix, 0) = 4.0_real32 * d0 - 5.0_real32 * d2 + d4
                        tmp(i, ix, 1) = t1 + t2
                        tmp(i, ix, 2) = t1 - t2
                        tmp(i, ix, 3) = t3 + t4
                        tmp(i, ix, 4) = t3 - t4
                        tmp(i, ix, 5) = 4.0_real32 * d1 - 5.0_real32 * d3 + d5
                    end do
                end do

                ! Pass 2: B_T along x (cols 0..5 -> wx 0..5)
                do iy = 0, 5
                    p = iy * 6
                    do i = 1, C
                        d0 = tmp(i, 0, iy)
                        d1 = tmp(i, 1, iy)
                        d2 = tmp(i, 2, iy)
                        d3 = tmp(i, 3, iy)
                        d4 = tmp(i, 4, iy)
                        d5 = tmp(i, 5, iy)

                        t1 = d4 - 4.0_real32 * d2
                        t2 = d3 - 4.0_real32 * d1
                        t3 = d4 - d2
                        t4 = 2.0_real32 * (d3 - d1)

                        V_all(i, tile, p + 1) = 4.0_real32 * d0 - 5.0_real32 * d2 + d4
                        V_all(i, tile, p + 2) = t1 + t2
                        V_all(i, tile, p + 3) = t1 - t2
                        V_all(i, tile, p + 4) = t3 + t4
                        V_all(i, tile, p + 5) = t3 - t4
                        V_all(i, tile, p + 6) = 4.0_real32 * d1 - 5.0_real32 * d3 + d5
                    end do
                end do
            end do
        end do
    end subroutine wino_fwd_board

    ! Winograd F(4x4, 3x3) inverse transform + bias add for one 8x8 board.
    ! Reads 4 tiles directly from M_all(:, t0+1 : t0+4, 1:36) into out_8x8(C, 8, 8).
    subroutine wino_inv_board(C, n_tiles, t0, M_all, bias, out_8x8)
        integer(int32), intent(in) :: C, n_tiles, t0
        real(real32),   intent(in) :: M_all(C, n_tiles, 36)
        real(real32),   intent(in) :: bias(C)
        real(real32),   intent(out) :: out_8x8(C, 8, 8)

        real(real32) :: tmp(C, 0:5, 0:3)
        real(real32) :: m0, m1, m2, m3, m4, m5, s12, d12, s34, d34
        integer(int32) :: ty, tx, x0, y0, ix, iy, i, tile

        do ty = 0, 1
            y0 = ty * 4 + 1
            do tx = 0, 1
                x0 = tx * 4 + 1
                tile = t0 + ty * 2 + tx + 1

                ! Pass 1: A_T along wy (0..5 -> oy 0..3)
                do ix = 0, 5
                    do i = 1, C
                        m0 = M_all(i, tile, 0 * 6 + ix + 1)
                        m1 = M_all(i, tile, 1 * 6 + ix + 1)
                        m2 = M_all(i, tile, 2 * 6 + ix + 1)
                        m3 = M_all(i, tile, 3 * 6 + ix + 1)
                        m4 = M_all(i, tile, 4 * 6 + ix + 1)
                        m5 = M_all(i, tile, 5 * 6 + ix + 1)

                        s12 = m1 + m2
                        d12 = m1 - m2
                        s34 = m3 + m4
                        d34 = m3 - m4

                        tmp(i, ix, 0) = m0 + s12 + s34
                        tmp(i, ix, 1) = d12 + 2.0_real32 * d34
                        tmp(i, ix, 2) = s12 + 4.0_real32 * s34
                        tmp(i, ix, 3) = d12 + 8.0_real32 * d34 + m5
                    end do
                end do

                ! Pass 2: A_T along wx (0..5 -> ox 0..3) + bias
                do iy = 0, 3
                    do i = 1, C
                        m0 = tmp(i, 0, iy)
                        m1 = tmp(i, 1, iy)
                        m2 = tmp(i, 2, iy)
                        m3 = tmp(i, 3, iy)
                        m4 = tmp(i, 4, iy)
                        m5 = tmp(i, 5, iy)

                        s12 = m1 + m2
                        d12 = m1 - m2
                        s34 = m3 + m4
                        d34 = m3 - m4

                        out_8x8(i, x0 + 0, y0 + iy) = (m0 + s12 + s34) + bias(i)
                        out_8x8(i, x0 + 1, y0 + iy) = (d12 + 2.0_real32 * d34) + bias(i)
                        out_8x8(i, x0 + 2, y0 + iy) = (s12 + 4.0_real32 * s34) + bias(i)
                        out_8x8(i, x0 + 3, y0 + iy) = (d12 + 8.0_real32 * d34 + m5) + bias(i)
                    end do
                end do
            end do
        end do
    end subroutine wino_inv_board

    ! RMSNorm2d + ReLU from 8x8 into padded 0:9x0:9 (border zeroed).
    subroutine rmsnorm_relu_to_pad(C, inp, gamma, beta, pad)
        integer(int32), intent(in) :: C
        real(real32),   intent(in) :: inp(C, 8, 8)
        real(real32),   intent(in) :: gamma(C), beta(C)
        real(real32),   intent(out) :: pad(C, 0:9, 0:9)

        real(real32) :: inv_C, sum_sq, inv_rms, v
        integer(int32) :: fl, rk, i

        pad(:, 0:9, 0) = 0.0_real32
        pad(:, 0:9, 9) = 0.0_real32
        pad(:, 0, 1:8) = 0.0_real32
        pad(:, 9, 1:8) = 0.0_real32

        inv_C = 1.0_real32 / real(C, real32)
        do rk = 1, 8
            do fl = 1, 8
                sum_sq = 0.0_real32
                do i = 1, C
                    v = inp(i, fl, rk)
                    sum_sq = sum_sq + v * v
                end do
                inv_rms = 1.0_real32 / sqrt(sum_sq * inv_C + RMS_EPS)
                do i = 1, C
                    pad(i, fl, rk) = max(0.0_real32, inp(i, fl, rk) * inv_rms * gamma(i) + beta(i))
                end do
            end do
        end do
    end subroutine rmsnorm_relu_to_pad

    ! In-place RMSNorm2d + ReLU on 8x8 buffer.
    subroutine rmsnorm_relu_inplace(C, buf, gamma, beta)
        integer(int32), intent(in) :: C
        real(real32),   intent(inout) :: buf(C, 8, 8)
        real(real32),   intent(in) :: gamma(C), beta(C)

        real(real32) :: inv_C, sum_sq, inv_rms, v
        integer(int32) :: fl, rk, i

        inv_C = 1.0_real32 / real(C, real32)
        do rk = 1, 8
            do fl = 1, 8
                sum_sq = 0.0_real32
                do i = 1, C
                    v = buf(i, fl, rk)
                    sum_sq = sum_sq + v * v
                end do
                inv_rms = 1.0_real32 / sqrt(sum_sq * inv_C + RMS_EPS)
                do i = 1, C
                    buf(i, fl, rk) = max(0.0_real32, buf(i, fl, rk) * inv_rms * gamma(i) + beta(i))
                end do
            end do
        end do
    end subroutine rmsnorm_relu_inplace

    ! 1. Unpack packed (332, B) uint8 states directly into padded 52-channel board
    !    and run Winograd forward transform for the stem 3x3 conv.
    !    Note: input_scale is pre-folded into U_stem weights.
    subroutine v2_unpack_and_wino_stem(B, packed, V_stem, n_threads)
        integer(int32), intent(in) :: B, n_threads
        integer(int8),  intent(in) :: packed(STATE_BYTES, B)
        real(real32),   intent(out) :: V_stem(STEM_C, 4 * B, 36)

        real(real32) :: pad(STEM_C, 0:9, 0:9)
        real(real32) :: sc(12)
        integer(int64) :: masks(40), w
        integer(int32) :: bi, m, sq, rk, fl, nt

        if (B <= 0) return
        nt = max(1, n_threads)

        !$omp parallel do if(B >= 2 .and. nt > 1) num_threads(nt) schedule(static) &
        !$omp private(bi, pad, sc, masks, w, m, sq, rk, fl)
        do bi = 1, B
            pad = 0.0_real32
            masks = transfer(packed(1:320, bi), masks)
            do m = 1, 40
                w = masks(m)
                do while (w /= 0_int64)
                    sq = trailz(w)
                    w = iand(w, w - 1_int64)
                    rk = ishft(sq, -3) + 1
                    fl = iand(sq, 7) + 1
                    pad(m, fl, rk) = 1.0_real32
                end do
            end do
            do m = 1, 12
                sc(m) = real(packed(320 + m, bi), real32)
            end do
            do rk = 1, 8
                do fl = 1, 8
                    pad(41:52, fl, rk) = sc
                end do
            end do
            call wino_fwd_board(STEM_C, 4 * B, 4 * (bi - 1), pad, V_stem)
        end do
        !$omp end parallel do
    end subroutine v2_unpack_and_wino_stem

    ! 2. Stem epilogue: inverse Winograd + bias -> H, then RMSNorm+ReLU -> Winograd fwd for block 0 conv1
    !    (or in-place RMSNorm+ReLU on H when has_blocks == 0).
    subroutine v2_stem_epilogue(B, C, M_stem, stem_bias, gamma1, beta1, has_blocks, H, V_next, n_threads)
        integer(int32), intent(in) :: B, C, has_blocks, n_threads
        real(real32),   intent(in) :: M_stem(C, 4 * B, 36)
        real(real32),   intent(in) :: stem_bias(C), gamma1(C), beta1(C)
        real(real32),   intent(out) :: H(C, 8, 8, B)
        real(real32),   intent(out) :: V_next(C, 4 * B, 36)

        real(real32) :: pad(C, 0:9, 0:9)
        integer(int32) :: bi, nt

        if (B <= 0) return
        nt = max(1, n_threads)

        !$omp parallel do if(B >= 2 .and. nt > 1) num_threads(nt) schedule(static) &
        !$omp private(bi, pad)
        do bi = 1, B
            call wino_inv_board(C, 4 * B, 4 * (bi - 1), M_stem, stem_bias, H(:, :, :, bi))
            if (has_blocks /= 0) then
                call rmsnorm_relu_to_pad(C, H(:, :, :, bi), gamma1, beta1, pad)
                call wino_fwd_board(C, 4 * B, 4 * (bi - 1), pad, V_next)
            else
                call rmsnorm_relu_inplace(C, H(:, :, :, bi), gamma1, beta1)
            end if
        end do
        !$omp end parallel do
    end subroutine v2_stem_epilogue

    ! 3. Mid-block transition: inverse Winograd + b1 -> RMSNorm2 + ReLU -> Winograd fwd.
    !    Does not touch H at all.
    subroutine v2_mid_block(B, C, M_in, b1, gamma2, beta2, V_out, n_threads)
        integer(int32), intent(in) :: B, C, n_threads
        real(real32),   intent(in) :: M_in(C, 4 * B, 36)
        real(real32),   intent(in) :: b1(C), gamma2(C), beta2(C)
        real(real32),   intent(out) :: V_out(C, 4 * B, 36)

        real(real32) :: buf(C, 8, 8)
        real(real32) :: pad(C, 0:9, 0:9)
        integer(int32) :: bi, nt

        if (B <= 0) return
        nt = max(1, n_threads)

        !$omp parallel do if(B >= 2 .and. nt > 1) num_threads(nt) schedule(static) &
        !$omp private(bi, buf, pad)
        do bi = 1, B
            call wino_inv_board(C, 4 * B, 4 * (bi - 1), M_in, b1, buf)
            call rmsnorm_relu_to_pad(C, buf, gamma2, beta2, pad)
            call wino_fwd_board(C, 4 * B, 4 * (bi - 1), pad, V_out)
        end do
        !$omp end parallel do
    end subroutine v2_mid_block

    ! 4. End-of-block fusion: inverse Winograd + b2 -> SE (mean+max pool + MLP + sigmoid/shift)
    !    -> residual add into H -> next RMSNorm+ReLU (-> Winograd fwd if not last, else in-place H).
    !    fc1_w: (2*C, se_C) Fortran col-major (= PyTorch (se_C, 2*C) row-major).
    !    fc2_w: (2*C, se_C) Fortran col-major (= PyTorch (2*C, se_C).T row-major).
    subroutine v2_end_block(B, C, se_C, M_in, b2, fc1_w, fc1_b, fc2_w, fc2_b, &
                            next_gamma, next_beta, is_last, H, V_next, n_threads)
        integer(int32), intent(in) :: B, C, se_C, is_last, n_threads
        real(real32),   intent(in) :: M_in(C, 4 * B, 36)
        real(real32),   intent(in) :: b2(C)
        real(real32),   intent(in) :: fc1_w(2 * C, se_C), fc1_b(se_C)
        real(real32),   intent(in) :: fc2_w(2 * C, se_C), fc2_b(2 * C)
        real(real32),   intent(in) :: next_gamma(C), next_beta(C)
        real(real32),   intent(inout) :: H(C, 8, 8, B)
        real(real32),   intent(out) :: V_next(C, 4 * B, 36)

        real(real32) :: buf(C, 8, 8), pad(C, 0:9, 0:9)
        real(real32) :: g(2 * C), sb(2 * C), scale(C), shift(C), h_se(se_C)
        real(real32) :: ssum, smx, acc, hj, v
        integer(int32) :: bi, fl, rk, i, j, c2, nt

        if (B <= 0) return
        c2 = 2 * C
        nt = max(1, n_threads)

        !$omp parallel do if(B >= 2 .and. nt > 1) num_threads(nt) schedule(static) &
        !$omp private(bi, buf, pad, g, sb, scale, shift, h_se, ssum, smx, acc, hj, v, fl, rk, i, j)
        do bi = 1, B
            call wino_inv_board(C, 4 * B, 4 * (bi - 1), M_in, b2, buf)

            ! Global mean and max pool over 8x8
            do i = 1, C
                g(i) = 0.0_real32
                g(C + i) = buf(i, 1, 1)
            end do
            do rk = 1, 8
                do fl = 1, 8
                    do i = 1, C
                        v = buf(i, fl, rk)
                        g(i) = g(i) + v
                        if (v > g(C + i)) g(C + i) = v
                    end do
                end do
            end do
            do i = 1, C
                g(i) = g(i) * (1.0_real32 / 64.0_real32)
            end do

            ! SE fc1 + ReLU
            do j = 1, se_C
                acc = fc1_b(j)
                do i = 1, c2
                    acc = acc + fc1_w(i, j) * g(i)
                end do
                if (acc > 0.0_real32) then
                    h_se(j) = acc
                else
                    h_se(j) = 0.0_real32
                end if
            end do

            ! SE fc2 (sparse over active ReLU neurons)
            do i = 1, c2
                sb(i) = fc2_b(i)
            end do
            do j = 1, se_C
                hj = h_se(j)
                if (hj /= 0.0_real32) then
                    do i = 1, c2
                        sb(i) = sb(i) + hj * fc2_w(i, j)
                    end do
                end if
            end do

            ! Sigmoid scale + shift
            do i = 1, C
                scale(i) = 1.0_real32 / (1.0_real32 + exp(-sb(i)))
                shift(i) = sb(C + i)
            end do

            ! Residual update in place
            do rk = 1, 8
                do fl = 1, 8
                    do i = 1, C
                        H(i, fl, rk, bi) = H(i, fl, rk, bi) + buf(i, fl, rk) * scale(i) + shift(i)
                    end do
                end do
            end do

            if (is_last == 0) then
                call rmsnorm_relu_to_pad(C, H(:, :, :, bi), next_gamma, next_beta, pad)
                call wino_fwd_board(C, 4 * B, 4 * (bi - 1), pad, V_next)
            else
                call rmsnorm_relu_inplace(C, H(:, :, :, bi), next_gamma, next_beta)
            end if
        end do
        !$omp end parallel do
    end subroutine v2_end_block

    ! Helper: evaluate value head from biased heads_in(D_heads, 64, bi).
    subroutine eval_value_head(D_heads, val_off, hd, val_gamma, val_beta, &
                               val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b, wdl_out)
        integer(int32), intent(in) :: D_heads, val_off
        real(real32),   intent(in) :: hd(D_heads, 64)
        real(real32),   intent(in) :: val_gamma(8), val_beta(8)
        real(real32),   intent(in) :: val_fc1_w(512, 128), val_fc1_b(128)
        real(real32),   intent(in) :: val_fc2_w(128, 3), val_fc2_b(3)
        real(real32),   intent(out) :: wdl_out(3)

        real(real32) :: v512(512), vh1(128)
        real(real32) :: sum_sq, inv_rms, v, acc
        integer(int32) :: sq, c, j, base

        do sq = 1, 64
            sum_sq = 0.0_real32
            do c = 1, 8
                v = hd(val_off + c, sq)
                sum_sq = sum_sq + v * v
            end do
            inv_rms = 1.0_real32 / sqrt(sum_sq * 0.125_real32 + RMS_EPS)
            base = (sq - 1) * 8
            do c = 1, 8
                v512(base + c) = max(0.0_real32, hd(val_off + c, sq) * inv_rms * val_gamma(c) + val_beta(c))
            end do
        end do

        do j = 1, 128
            acc = val_fc1_b(j)
            do c = 1, 512
                acc = acc + val_fc1_w(c, j) * v512(c)
            end do
            if (acc > 0.0_real32) then
                vh1(j) = acc
            else
                vh1(j) = 0.0_real32
            end if
        end do

        do j = 1, 3
            acc = val_fc2_b(j)
            do c = 1, 128
                acc = acc + val_fc2_w(c, j) * vh1(c)
            end do
            wdl_out(j) = acc
        end do
    end subroutine eval_value_head

    ! 5. Sparse legal policy head + softmax + value head -> W-L scalar.
    !    heads_in: (D_heads, 64, B) where D_heads = 2*key_size + 16.
    !    [1:K]=Q, [K+1:2K]=K, [2K+1:2K+4]=promo_from, [2K+5:2K+8]=promo_to, [2K+9:2K+16]=val_conv.
    subroutine v2_heads_legal(B, key_size, heads_in, b_heads, val_gamma, val_beta, &
                              val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b, &
                              ids, n_moves, max_nm, priors_out, values_out, n_threads)
        integer(int32), intent(in) :: B, key_size, max_nm, n_threads
        real(real32),   intent(inout) :: heads_in(2 * key_size + 16, 64, B)
        real(real32),   intent(in) :: b_heads(2 * key_size + 16)
        real(real32),   intent(in) :: val_gamma(8), val_beta(8)
        real(real32),   intent(in) :: val_fc1_w(512, 128), val_fc1_b(128)
        real(real32),   intent(in) :: val_fc2_w(128, 3), val_fc2_b(3)
        integer(int16), intent(in) :: ids(MAX_LEGAL, B)
        integer(int32), intent(in) :: n_moves(B)
        real(real32),   intent(out) :: priors_out(max_nm, B)
        real(real32),   intent(out) :: values_out(B)

        real(real32) :: logits(MAX_LEGAL), wdl(3)
        real(real32) :: qk_scale, dot, mx, ssum, inv_sum
        real(real32) :: e0, e1, e2, wmx
        integer(int32) :: d_heads, pf_off, pt_off, val_off
        integer(int32) :: bi, sq, i, m, nm, aid, a, bsq, pch, nt

        call init_nn_v2_tables()
        if (B <= 0) return

        d_heads = 2 * key_size + 16
        pf_off = 2 * key_size
        pt_off = 2 * key_size + 4
        val_off = 2 * key_size + 8
        qk_scale = 1.0_real32 / sqrt(real(key_size, real32))
        nt = max(1, n_threads)

        !$omp parallel do if(B >= 2 .and. nt > 1) num_threads(nt) schedule(static) &
        !$omp private(bi, sq, i, m, nm, aid, a, bsq, pch, logits, wdl, dot, mx, ssum, inv_sum, e0, e1, e2, wmx)
        do bi = 1, B
            ! Add head biases in place
            do sq = 1, 64
                do i = 1, d_heads
                    heads_in(i, sq, bi) = heads_in(i, sq, bi) + b_heads(i)
                end do
            end do

            ! Sparse legal policy logits
            nm = n_moves(bi)
            if (nm > 0) then
                mx = -1.0e30_real32
                do m = 1, nm
                    aid = int(ids(m, bi), int32)
                    if (aid < 0 .or. aid >= N_ACTIONS) then
                        logits(m) = -1.0e9_real32
                    else
                        a = int(action_from(aid), int32) + 1
                        bsq = int(action_to(aid), int32) + 1
                        pch = int(action_promo_ch(aid), int32)
                        dot = 0.0_real32
                        do i = 1, key_size
                            dot = dot + heads_in(i, a, bi) * heads_in(key_size + i, bsq, bi)
                        end do
                        dot = dot * qk_scale
                        if (pch > 0) then
                            dot = dot + heads_in(pf_off + pch, a, bi) + heads_in(pt_off + pch, bsq, bi)
                        end if
                        logits(m) = dot
                    end if
                    if (logits(m) > mx) mx = logits(m)
                end do
                ssum = 0.0_real32
                do m = 1, nm
                    logits(m) = exp(logits(m) - mx)
                    ssum = ssum + logits(m)
                end do
                inv_sum = 1.0_real32 / ssum
                do m = 1, nm
                    priors_out(m, bi) = logits(m) * inv_sum
                end do
            end if

            ! Value head -> W - L
            call eval_value_head(d_heads, val_off, heads_in(:, :, bi), val_gamma, val_beta, &
                                 val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b, wdl)
            wmx = max(wdl(1), max(wdl(2), wdl(3)))
            e0 = exp(wdl(1) - wmx)
            e1 = exp(wdl(2) - wmx)
            e2 = exp(wdl(3) - wmx)
            values_out(bi) = (e0 - e2) / (e0 + e1 + e2)
        end do
        !$omp end parallel do
    end subroutine v2_heads_legal

    ! 6. Full 1880-action policy logits + 3 WDL logits for exact parity testing.
    subroutine v2_heads_full(B, key_size, heads_in, b_heads, val_gamma, val_beta, &
                             val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b, &
                             policy_out, wdl_out, n_threads)
        integer(int32), intent(in) :: B, key_size, n_threads
        real(real32),   intent(inout) :: heads_in(2 * key_size + 16, 64, B)
        real(real32),   intent(in) :: b_heads(2 * key_size + 16)
        real(real32),   intent(in) :: val_gamma(8), val_beta(8)
        real(real32),   intent(in) :: val_fc1_w(512, 128), val_fc1_b(128)
        real(real32),   intent(in) :: val_fc2_w(128, 3), val_fc2_b(3)
        real(real32),   intent(out) :: policy_out(N_ACTIONS, B)
        real(real32),   intent(out) :: wdl_out(3, B)

        real(real32) :: qk_scale, dot
        integer(int32) :: d_heads, pf_off, pt_off, val_off
        integer(int32) :: bi, sq, i, aid, a, bsq, pch, nt

        call init_nn_v2_tables()
        if (B <= 0) return

        d_heads = 2 * key_size + 16
        pf_off = 2 * key_size
        pt_off = 2 * key_size + 4
        val_off = 2 * key_size + 8
        qk_scale = 1.0_real32 / sqrt(real(key_size, real32))
        nt = max(1, n_threads)

        !$omp parallel do if(B >= 2 .and. nt > 1) num_threads(nt) schedule(static) &
        !$omp private(bi, sq, i, aid, a, bsq, pch, dot)
        do bi = 1, B
            do sq = 1, 64
                do i = 1, d_heads
                    heads_in(i, sq, bi) = heads_in(i, sq, bi) + b_heads(i)
                end do
            end do

            do aid = 0, N_ACTIONS - 1
                a = int(action_from(aid), int32) + 1
                bsq = int(action_to(aid), int32) + 1
                pch = int(action_promo_ch(aid), int32)
                dot = 0.0_real32
                do i = 1, key_size
                    dot = dot + heads_in(i, a, bi) * heads_in(key_size + i, bsq, bi)
                end do
                dot = dot * qk_scale
                if (pch > 0) then
                    dot = dot + heads_in(pf_off + pch, a, bi) + heads_in(pt_off + pch, bsq, bi)
                end if
                policy_out(aid + 1, bi) = dot
            end do

            call eval_value_head(d_heads, val_off, heads_in(:, :, bi), val_gamma, val_beta, &
                                 val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b, wdl_out(:, bi))
        end do
        !$omp end parallel do
    end subroutine v2_heads_full

end module bb_nn_v2

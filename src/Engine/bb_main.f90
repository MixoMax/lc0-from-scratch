module bb_main
    use iso_c_binding, only: c_char, c_f_pointer, c_int16_t, c_int32_t, c_int64_t, c_int8_t, c_float, c_loc, c_ptr, c_null_ptr
    use iso_fortran_env, only: int8, int16, int32, int64, real32
    use precomputed_attack_tables, only: MAX_LEGAL, STATE_BYTES, init_attack_tables
    use bitboard_engine
    use bb_search
    implicit none
    private

    public :: f_init_engine
    public :: f_pool_create, f_pool_create_v2, f_pool_destroy
    public :: f_pool_step_slot, f_pool_step_slot_nhwc, f_pool_accept_slot
    public :: f_pool_finished_meta, f_pool_copy_finished, f_pool_copy_finished_v2
    public :: f_unpack_states_nhwc
    public :: f_test_perft, f_test_action_id, f_test_play_and_encode

contains

    subroutine f_init_engine() bind(C, name="f_init_engine")
        call init_attack_tables()
    end subroutine f_init_engine

    type(c_ptr) function f_pool_create(n_slots, games_per_slot, visits, plies, n_threads, seed) bind(C, name="f_pool_create")
        integer(c_int32_t), value :: n_slots, games_per_slot, visits, plies, n_threads
        integer(c_int64_t), value :: seed
        type(SelfPlayPool), pointer :: pool

        allocate(pool)
        call pool_create(pool, int(n_slots, int32), int(games_per_slot, int32), &
                         int(visits, int32), int(plies, int32), int(n_threads, int32), int(seed, int64))
        f_pool_create = c_loc(pool)
    end function f_pool_create

    type(c_ptr) function f_pool_create_v2(n_slots, games_per_slot, visits, fast_visits, full_prob, &
                                          forced_k, leaves_per_game, plies, n_threads, seed) &
                                          bind(C, name="f_pool_create_v2")
        integer(c_int32_t), value :: n_slots, games_per_slot, visits, fast_visits
        real(c_float), value :: full_prob, forced_k
        integer(c_int32_t), value :: leaves_per_game, plies, n_threads
        integer(c_int64_t), value :: seed
        type(SelfPlayPool), pointer :: pool

        allocate(pool)
        call pool_create_v2(pool, int(n_slots, int32), int(games_per_slot, int32), &
                            int(visits, int32), int(fast_visits, int32), &
                            real(full_prob, real32), real(forced_k, real32), &
                            int(leaves_per_game, int32), int(plies, int32), &
                            int(n_threads, int32), int(seed, int64))
        f_pool_create_v2 = c_loc(pool)
    end function f_pool_create_v2

    subroutine f_pool_destroy(pool_ptr) bind(C, name="f_pool_destroy")
        type(c_ptr), value :: pool_ptr
        type(SelfPlayPool), pointer :: pool

        call c_f_pointer(pool_ptr, pool)
        call pool_destroy(pool)
        deallocate(pool)
    end subroutine f_pool_destroy

    subroutine f_pool_step_slot(pool_ptr, slot_idx, states_ptr, ids_ptr, widest_out, searched_out, n_finished_out) bind(C, name="f_pool_step_slot")
        type(c_ptr), value :: pool_ptr, states_ptr, ids_ptr
        integer(c_int32_t), value :: slot_idx
        integer(c_int32_t), intent(out) :: widest_out, searched_out, n_finished_out

        type(SelfPlayPool), pointer :: pool
        integer(c_int8_t), pointer :: states(:, :)
        integer(c_int16_t), pointer :: ids(:, :)
        integer(int32) :: batch, widest, searched, n_finished

        call c_f_pointer(pool_ptr, pool)
        batch = pool%games_per_slot * pool%leaves_per_game
        call c_f_pointer(states_ptr, states, [STATE_BYTES, batch])
        call c_f_pointer(ids_ptr, ids, [MAX_LEGAL, batch])

        call pool_step_slot(pool, int(slot_idx, int32) + 1, states, ids, widest, searched, n_finished)
        widest_out = int(widest, c_int32_t)
        searched_out = int(searched, c_int32_t)
        n_finished_out = int(n_finished, c_int32_t)
    end subroutine f_pool_step_slot

    subroutine f_pool_step_slot_nhwc(pool_ptr, slot_idx, nhwc_ptr, ids_ptr, widest_out, searched_out, n_finished_out) bind(C, name="f_pool_step_slot_nhwc")
        type(c_ptr), value :: pool_ptr, nhwc_ptr, ids_ptr
        integer(c_int32_t), value :: slot_idx
        integer(c_int32_t), intent(out) :: widest_out, searched_out, n_finished_out

        type(SelfPlayPool), pointer :: pool
        integer(c_int8_t), pointer :: nhwc(:, :, :, :)
        integer(c_int16_t), pointer :: ids(:, :)
        integer(int32) :: batch, widest, searched, n_finished

        call c_f_pointer(pool_ptr, pool)
        batch = pool%games_per_slot * pool%leaves_per_game
        call c_f_pointer(nhwc_ptr, nhwc, [64, 8, 8, batch])
        call c_f_pointer(ids_ptr, ids, [MAX_LEGAL, batch])

        call pool_step_slot_nhwc(pool, int(slot_idx, int32) + 1, nhwc, ids, widest, searched, n_finished)
        widest_out = int(widest, c_int32_t)
        searched_out = int(searched, c_int32_t)
        n_finished_out = int(n_finished, c_int32_t)
    end subroutine f_pool_step_slot_nhwc

    subroutine f_pool_accept_slot(pool_ptr, slot_idx, answers_ptr) bind(C, name="f_pool_accept_slot")
        type(c_ptr), value :: pool_ptr, answers_ptr
        integer(c_int32_t), value :: slot_idx

        type(SelfPlayPool), pointer :: pool
        real(c_float), pointer :: answers(:, :)
        integer(int32) :: batch

        call c_f_pointer(pool_ptr, pool)
        batch = pool%games_per_slot * pool%leaves_per_game
        call c_f_pointer(answers_ptr, answers, [MAX_LEGAL + 1, batch])
        call pool_accept_slot(pool, int(slot_idx, int32) + 1, answers)
    end subroutine f_pool_accept_slot

    subroutine f_pool_finished_meta(pool_ptr, slot_idx, game_idx, n_rows_out, width_out, capped_out) bind(C, name="f_pool_finished_meta")
        type(c_ptr), value :: pool_ptr
        integer(c_int32_t), value :: slot_idx, game_idx
        integer(c_int32_t), intent(out) :: n_rows_out, width_out, capped_out

        type(SelfPlayPool), pointer :: pool
        integer(int32) :: n_rows, width, capped

        call c_f_pointer(pool_ptr, pool)
        call pool_finished_meta(pool, int(slot_idx, int32) + 1, int(game_idx, int32) + 1, n_rows, width, capped)
        n_rows_out = int(n_rows, c_int32_t)
        width_out = int(width, c_int32_t)
        capped_out = int(capped, c_int32_t)
    end subroutine f_pool_finished_meta

    subroutine f_pool_copy_finished(pool_ptr, slot_idx, game_idx, states_ptr, ids_ptr, visits_ptr, wdl_ptr) bind(C, name="f_pool_copy_finished")
        type(c_ptr), value :: pool_ptr, states_ptr, ids_ptr, visits_ptr, wdl_ptr
        integer(c_int32_t), value :: slot_idx, game_idx

        type(SelfPlayPool), pointer :: pool
        integer(int32) :: s1, g1, n_rows, width, capped
        integer(c_int8_t), pointer :: states(:, :)
        integer(c_int16_t), pointer :: ids(:, :), visits(:, :)
        real(c_float), pointer :: wdl(:, :)

        call c_f_pointer(pool_ptr, pool)
        s1 = int(slot_idx, int32) + 1
        g1 = int(game_idx, int32) + 1
        call pool_finished_meta(pool, s1, g1, n_rows, width, capped)
        call c_f_pointer(states_ptr, states, [STATE_BYTES, n_rows])
        call c_f_pointer(ids_ptr, ids, [width, n_rows])
        call c_f_pointer(visits_ptr, visits, [width, n_rows])
        call c_f_pointer(wdl_ptr, wdl, [3, n_rows])
        call pool_copy_finished(pool, s1, g1, states, ids, visits, wdl)
    end subroutine f_pool_copy_finished

    subroutine f_pool_copy_finished_v2(pool_ptr, slot_idx, game_idx, states_ptr, ids_ptr, visits_ptr, &
                                         wdl_ptr, q_root_ptr, moves_left_ptr, flags_ptr) &
                                         bind(C, name="f_pool_copy_finished_v2")
        type(c_ptr), value :: pool_ptr, states_ptr, ids_ptr, visits_ptr, wdl_ptr
        type(c_ptr), value :: q_root_ptr, moves_left_ptr, flags_ptr
        integer(c_int32_t), value :: slot_idx, game_idx

        type(SelfPlayPool), pointer :: pool
        integer(int32) :: s1, g1, n_rows, width, capped
        integer(c_int8_t), pointer :: states(:, :), flags(:)
        integer(c_int16_t), pointer :: ids(:, :), visits(:, :), moves_left(:)
        real(c_float), pointer :: wdl(:, :), q_root(:)

        call c_f_pointer(pool_ptr, pool)
        s1 = int(slot_idx, int32) + 1
        g1 = int(game_idx, int32) + 1
        call pool_finished_meta(pool, s1, g1, n_rows, width, capped)
        call c_f_pointer(states_ptr, states, [STATE_BYTES, n_rows])
        call c_f_pointer(ids_ptr, ids, [width, n_rows])
        call c_f_pointer(visits_ptr, visits, [width, n_rows])
        call c_f_pointer(wdl_ptr, wdl, [3, n_rows])
        call c_f_pointer(q_root_ptr, q_root, [n_rows])
        call c_f_pointer(moves_left_ptr, moves_left, [n_rows])
        call c_f_pointer(flags_ptr, flags, [n_rows])
        call pool_copy_finished_v2(pool, s1, g1, states, ids, visits, wdl, q_root, moves_left, flags)
    end subroutine f_pool_copy_finished_v2

    subroutine f_unpack_states_nhwc(n, packed_ptr, nhwc_ptr) bind(C, name="f_unpack_states_nhwc")
        integer(c_int32_t), value :: n
        type(c_ptr), value :: packed_ptr, nhwc_ptr

        integer(int32) :: n_i
        integer(c_int8_t), pointer :: packed(:, :)
        integer(c_int8_t), pointer :: nhwc(:, :, :, :)

        n_i = int(n, int32)
        if (n_i <= 0) return
        call c_f_pointer(packed_ptr, packed, [STATE_BYTES, n_i])
        call c_f_pointer(nhwc_ptr, nhwc, [64, 8, 8, n_i])
        call unpack_states_nhwc(n_i, packed, nhwc)
    end subroutine f_unpack_states_nhwc

    ! --- Parity / test exports ---

    integer(c_int64_t) function f_test_perft(fen_ptr, fen_len, depth) bind(C, name="f_test_perft")
        type(c_ptr), value :: fen_ptr
        integer(c_int32_t), value :: fen_len, depth
        character(kind=c_char), pointer :: c_str(:)
        character(len=256) :: f_str
        integer(int32) :: i, n
        type(Board) :: b

        call init_attack_tables()
        n = min(256, int(fen_len, int32))
        if (n <= 0) then
            call board_init_startpos(b)
        else
            call c_f_pointer(fen_ptr, c_str, [n])
            f_str = ' '
            do i = 1, n
                f_str(i:i) = c_str(i)
            end do
            call board_from_fen(f_str(1:n), b)
        end if
        f_test_perft = int(perft(b, int(depth, int32)), c_int64_t)
    end function f_test_perft

    integer(c_int32_t) function f_test_action_id(turn, ksq, from_sq, to_sq, promo) bind(C, name="f_test_action_id")
        integer(c_int32_t), value :: turn, ksq, from_sq, to_sq, promo
        integer(int32) :: mv

        call init_attack_tables()
        mv = pack_move(int(from_sq, int32), int(to_sq, int32), int(promo, int32), FLAG_NONE)
        f_test_action_id = int(move_to_action_id(int(turn, int32), int(ksq, int32), mv), c_int32_t)
    end function f_test_action_id

    subroutine f_test_play_and_encode(fen_ptr, fen_len, n_hist, hist_from, hist_to, hist_promo, &
                                      state_out, ids_out, n_moves_out, occ_out, is_term_out, term_val_out) &
                                      bind(C, name="f_test_play_and_encode")
        type(c_ptr), value :: fen_ptr
        integer(c_int32_t), value :: fen_len, n_hist
        integer(c_int32_t), intent(in) :: hist_from(*), hist_to(*), hist_promo(*)
        integer(c_int8_t), intent(out) :: state_out(STATE_BYTES)
        integer(c_int16_t), intent(out) :: ids_out(MAX_LEGAL)
        integer(c_int32_t), intent(out) :: n_moves_out, occ_out, is_term_out
        real(c_float), intent(out) :: term_val_out

        character(kind=c_char), pointer :: c_str(:)
        character(len=256) :: f_str
        type(Board) :: b
        integer(int32) :: i, j, n, moves(MAX_LEGAL), nm, occ, fsq, tsq, pr, picked
        logical :: is_term
        real :: tval

        call init_attack_tables()
        n = min(256, int(fen_len, int32))
        if (n <= 0) then
            call board_init_startpos(b)
        else
            call c_f_pointer(fen_ptr, c_str, [n])
            f_str = ' '
            do i = 1, n
                f_str(i:i) = c_str(i)
            end do
            call board_from_fen(f_str(1:n), b)
        end if

        do i = 1, int(n_hist, int32)
            call generate_legal_moves(b, moves, nm)
            fsq = int(hist_from(i), int32)
            tsq = int(hist_to(i), int32)
            pr = int(hist_promo(i), int32)
            picked = 0
            do j = 1, nm
                if (mv_from(moves(j)) == fsq .and. mv_to(moves(j)) == tsq .and. mv_promo(moves(j)) == pr) then
                    picked = moves(j)
                    exit
                end if
            end do
            if (picked == 0) then
                n_moves_out = -1
                return
            end if
            call make_move(b, picked)
        end do

        call generate_legal_moves(b, moves, nm)
        occ = count_occurrences(b)
        call terminal_value(b, occ, nm, is_term, tval)
        call encode_board(b, occ, state_out)
        ids_out = int(1880, c_int16_t)
        if (nm > 0) call fill_move_ids(b, moves, nm, ids_out(1:nm))

        n_moves_out = int(nm, c_int32_t)
        occ_out = int(occ, c_int32_t)
        if (is_term) then
            is_term_out = 1
        else
            is_term_out = 0
        end if
        term_val_out = real(tval, c_float)
    end subroutine f_test_play_and_encode

end module bb_main

module bb_main
    use iso_c_binding, only: c_char, c_f_pointer, c_int16_t, c_int32_t, c_int64_t, c_int8_t, c_float, c_loc, c_ptr, c_null_ptr
    use iso_fortran_env, only: int8, int16, int32, int64, real32
    use precomputed_attack_tables, only: MAX_LEGAL, STATE_BYTES, init_attack_tables
    use bitboard_engine
    use bb_search
    use bb_nn_v2
    use bb_uci_search
    implicit none
    private

    public :: f_init_engine
    public :: f_pool_create, f_pool_create_v2, f_pool_destroy
    public :: f_pool_set_v2_options, f_pool_set_eval_cache, f_pool_bump_eval_gen
    public :: f_pool_step_slot, f_pool_step_slot_nhwc, f_pool_accept_slot
    public :: f_pool_accept_and_step_slot, f_pool_accept_and_step_slot_nhwc
    public :: f_pool_finished_meta, f_pool_copy_finished, f_pool_copy_finished_v2
    public :: f_unpack_states_nhwc
    public :: f_v2_unpack_and_wino_stem, f_v2_stem_epilogue
    public :: f_v2_mid_block, f_v2_end_block
    public :: f_v2_heads_legal, f_v2_heads_full
    public :: f_uci_create, f_uci_destroy, f_uci_new_game
    public :: f_uci_set_position, f_uci_position_info
    public :: f_uci_collect_batch, f_uci_accept_batch, f_uci_best_move, f_uci_root_stats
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

    subroutine f_pool_set_v2_options(pool_ptr, fast_early_stop, single_move_skip, &
                                     resign_threshold, resign_plies, resign_disable_prob, &
                                     draw_adj_ply, draw_adj_halfmove, draw_adj_threshold, draw_adj_plies) &
                                     bind(C, name="f_pool_set_v2_options")
        type(c_ptr), value :: pool_ptr
        integer(c_int32_t), value :: fast_early_stop, single_move_skip
        real(c_float), value :: resign_threshold, resign_disable_prob, draw_adj_threshold
        integer(c_int32_t), value :: resign_plies, draw_adj_ply, draw_adj_halfmove, draw_adj_plies
        type(SelfPlayPool), pointer :: pool

        call c_f_pointer(pool_ptr, pool)
        call pool_set_v2_options(pool, fast_early_stop /= 0, single_move_skip /= 0, &
                                 real(resign_threshold, real32), int(resign_plies, int32), &
                                 real(resign_disable_prob, real32), int(draw_adj_ply, int32), &
                                 int(draw_adj_halfmove, int32), real(draw_adj_threshold, real32), &
                                 int(draw_adj_plies, int32))
    end subroutine f_pool_set_v2_options

    subroutine f_pool_set_eval_cache(pool_ptr, cache_mb) bind(C, name="f_pool_set_eval_cache")
        type(c_ptr), value :: pool_ptr
        integer(c_int32_t), value :: cache_mb
        type(SelfPlayPool), pointer :: pool

        call c_f_pointer(pool_ptr, pool)
        call pool_set_eval_cache(pool, int(cache_mb, int32))
    end subroutine f_pool_set_eval_cache

    subroutine f_pool_bump_eval_gen(pool_ptr) bind(C, name="f_pool_bump_eval_gen")
        type(c_ptr), value :: pool_ptr
        type(SelfPlayPool), pointer :: pool

        call c_f_pointer(pool_ptr, pool)
        call pool_bump_eval_gen(pool)
    end subroutine f_pool_bump_eval_gen

    subroutine f_pool_accept_and_step_slot(pool_ptr, slot_idx, answers_ptr, states_ptr, ids_ptr, &
                                           widest_out, searched_out, n_finished_out) &
                                           bind(C, name="f_pool_accept_and_step_slot")
        type(c_ptr), value :: pool_ptr, answers_ptr, states_ptr, ids_ptr
        integer(c_int32_t), value :: slot_idx
        integer(c_int32_t), intent(out) :: widest_out, searched_out, n_finished_out

        type(SelfPlayPool), pointer :: pool
        real(c_float), pointer :: answers(:, :)
        integer(c_int8_t), pointer :: states(:, :)
        integer(c_int16_t), pointer :: ids(:, :)
        integer(int32) :: batch, widest, searched, n_finished

        call c_f_pointer(pool_ptr, pool)
        batch = pool%games_per_slot * pool%leaves_per_game
        call c_f_pointer(answers_ptr, answers, [MAX_LEGAL + 1, batch])
        call c_f_pointer(states_ptr, states, [STATE_BYTES, batch])
        call c_f_pointer(ids_ptr, ids, [MAX_LEGAL, batch])

        call pool_accept_and_step_slot(pool, int(slot_idx, int32) + 1, .true., answers, &
                                       states, ids, widest, searched, n_finished)
        widest_out = int(widest, c_int32_t)
        searched_out = int(searched, c_int32_t)
        n_finished_out = int(n_finished, c_int32_t)
    end subroutine f_pool_accept_and_step_slot

    subroutine f_pool_accept_and_step_slot_nhwc(pool_ptr, slot_idx, answers_ptr, nhwc_ptr, ids_ptr, &
                                                widest_out, searched_out, n_finished_out) &
                                                bind(C, name="f_pool_accept_and_step_slot_nhwc")
        type(c_ptr), value :: pool_ptr, answers_ptr, nhwc_ptr, ids_ptr
        integer(c_int32_t), value :: slot_idx
        integer(c_int32_t), intent(out) :: widest_out, searched_out, n_finished_out

        type(SelfPlayPool), pointer :: pool
        real(c_float), pointer :: answers(:, :)
        integer(c_int8_t), pointer :: nhwc(:, :, :, :)
        integer(c_int16_t), pointer :: ids(:, :)
        integer(int32) :: batch, widest, searched, n_finished

        call c_f_pointer(pool_ptr, pool)
        batch = pool%games_per_slot * pool%leaves_per_game
        call c_f_pointer(answers_ptr, answers, [MAX_LEGAL + 1, batch])
        call c_f_pointer(nhwc_ptr, nhwc, [64, 8, 8, batch])
        call c_f_pointer(ids_ptr, ids, [MAX_LEGAL, batch])

        call pool_accept_and_step_slot_nhwc(pool, int(slot_idx, int32) + 1, .true., answers, &
                                            nhwc, ids, widest, searched, n_finished)
        widest_out = int(widest, c_int32_t)
        searched_out = int(searched, c_int32_t)
        n_finished_out = int(n_finished, c_int32_t)
    end subroutine f_pool_accept_and_step_slot_nhwc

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

    ! --- V2 Winograd NN kernels ---

    subroutine f_v2_unpack_and_wino_stem(B, packed_ptr, v_stem_ptr, n_threads) &
            bind(C, name="f_v2_unpack_and_wino_stem")
        integer(c_int32_t), value :: B, n_threads
        type(c_ptr), value :: packed_ptr, v_stem_ptr

        integer(int32) :: bi
        integer(c_int8_t), pointer :: packed(:, :)
        real(c_float), pointer :: v_stem(:, :, :)

        bi = int(B, int32)
        if (bi <= 0) return
        call c_f_pointer(packed_ptr, packed, [STATE_BYTES, bi])
        call c_f_pointer(v_stem_ptr, v_stem, [52, 4 * bi, 36])
        call v2_unpack_and_wino_stem(bi, packed, v_stem, int(n_threads, int32))
    end subroutine f_v2_unpack_and_wino_stem

    subroutine f_v2_stem_epilogue(B, C, m_stem_ptr, stem_bias_ptr, gamma1_ptr, beta1_ptr, &
                                  has_blocks, h_ptr, v_next_ptr, n_threads) &
            bind(C, name="f_v2_stem_epilogue")
        integer(c_int32_t), value :: B, C, has_blocks, n_threads
        type(c_ptr), value :: m_stem_ptr, stem_bias_ptr, gamma1_ptr, beta1_ptr, h_ptr, v_next_ptr

        integer(int32) :: bi, ci
        real(c_float), pointer :: m_stem(:, :, :), v_next(:, :, :)
        real(c_float), pointer :: stem_bias(:), gamma1(:), beta1(:), h(:, :, :, :)

        bi = int(B, int32); ci = int(C, int32)
        if (bi <= 0) return
        call c_f_pointer(m_stem_ptr, m_stem, [ci, 4 * bi, 36])
        call c_f_pointer(stem_bias_ptr, stem_bias, [ci])
        call c_f_pointer(gamma1_ptr, gamma1, [ci])
        call c_f_pointer(beta1_ptr, beta1, [ci])
        call c_f_pointer(h_ptr, h, [ci, 8, 8, bi])
        call c_f_pointer(v_next_ptr, v_next, [ci, 4 * bi, 36])
        call v2_stem_epilogue(bi, ci, m_stem, stem_bias, gamma1, beta1, &
                              int(has_blocks, int32), h, v_next, int(n_threads, int32))
    end subroutine f_v2_stem_epilogue

    subroutine f_v2_mid_block(B, C, m_in_ptr, b1_ptr, gamma2_ptr, beta2_ptr, v_out_ptr, n_threads) &
            bind(C, name="f_v2_mid_block")
        integer(c_int32_t), value :: B, C, n_threads
        type(c_ptr), value :: m_in_ptr, b1_ptr, gamma2_ptr, beta2_ptr, v_out_ptr

        integer(int32) :: bi, ci
        real(c_float), pointer :: m_in(:, :, :), v_out(:, :, :)
        real(c_float), pointer :: b1(:), gamma2(:), beta2(:)

        bi = int(B, int32); ci = int(C, int32)
        if (bi <= 0) return
        call c_f_pointer(m_in_ptr, m_in, [ci, 4 * bi, 36])
        call c_f_pointer(b1_ptr, b1, [ci])
        call c_f_pointer(gamma2_ptr, gamma2, [ci])
        call c_f_pointer(beta2_ptr, beta2, [ci])
        call c_f_pointer(v_out_ptr, v_out, [ci, 4 * bi, 36])
        call v2_mid_block(bi, ci, m_in, b1, gamma2, beta2, v_out, int(n_threads, int32))
    end subroutine f_v2_mid_block

    subroutine f_v2_end_block(B, C, se_C, m_in_ptr, b2_ptr, fc1_w_ptr, fc1_b_ptr, &
                              fc2_w_ptr, fc2_b_ptr, next_gamma_ptr, next_beta_ptr, &
                              is_last, h_ptr, v_next_ptr, n_threads) &
            bind(C, name="f_v2_end_block")
        integer(c_int32_t), value :: B, C, se_C, is_last, n_threads
        type(c_ptr), value :: m_in_ptr, b2_ptr, fc1_w_ptr, fc1_b_ptr, fc2_w_ptr, fc2_b_ptr
        type(c_ptr), value :: next_gamma_ptr, next_beta_ptr, h_ptr, v_next_ptr

        integer(int32) :: bi, ci, sei
        real(c_float), pointer :: m_in(:, :, :), v_next(:, :, :), h(:, :, :, :)
        real(c_float), pointer :: b2(:), fc1_w(:, :), fc1_b(:), fc2_w(:, :), fc2_b(:)
        real(c_float), pointer :: next_gamma(:), next_beta(:)

        bi = int(B, int32); ci = int(C, int32); sei = int(se_C, int32)
        if (bi <= 0) return
        call c_f_pointer(m_in_ptr, m_in, [ci, 4 * bi, 36])
        call c_f_pointer(b2_ptr, b2, [ci])
        call c_f_pointer(fc1_w_ptr, fc1_w, [2 * ci, sei])
        call c_f_pointer(fc1_b_ptr, fc1_b, [sei])
        call c_f_pointer(fc2_w_ptr, fc2_w, [2 * ci, sei])
        call c_f_pointer(fc2_b_ptr, fc2_b, [2 * ci])
        call c_f_pointer(next_gamma_ptr, next_gamma, [ci])
        call c_f_pointer(next_beta_ptr, next_beta, [ci])
        call c_f_pointer(h_ptr, h, [ci, 8, 8, bi])
        call c_f_pointer(v_next_ptr, v_next, [ci, 4 * bi, 36])
        call v2_end_block(bi, ci, sei, m_in, b2, fc1_w, fc1_b, fc2_w, fc2_b, &
                          next_gamma, next_beta, int(is_last, int32), h, v_next, int(n_threads, int32))
    end subroutine f_v2_end_block

    subroutine f_v2_heads_legal(B, key_size, heads_ptr, b_heads_ptr, val_gamma_ptr, val_beta_ptr, &
                                val_fc1_w_ptr, val_fc1_b_ptr, val_fc2_w_ptr, val_fc2_b_ptr, &
                                ids_ptr, n_moves_ptr, max_nm, priors_ptr, values_ptr, n_threads) &
            bind(C, name="f_v2_heads_legal")
        integer(c_int32_t), value :: B, key_size, max_nm, n_threads
        type(c_ptr), value :: heads_ptr, b_heads_ptr, val_gamma_ptr, val_beta_ptr
        type(c_ptr), value :: val_fc1_w_ptr, val_fc1_b_ptr, val_fc2_w_ptr, val_fc2_b_ptr
        type(c_ptr), value :: ids_ptr, n_moves_ptr, priors_ptr, values_ptr

        integer(int32) :: bi, ki, d_heads, mnm
        real(c_float), pointer :: heads(:, :, :), b_heads(:), val_gamma(:), val_beta(:)
        real(c_float), pointer :: val_fc1_w(:, :), val_fc1_b(:), val_fc2_w(:, :), val_fc2_b(:)
        integer(c_int16_t), pointer :: ids(:, :)
        integer(c_int32_t), pointer :: n_moves(:)
        real(c_float), pointer :: priors(:, :), values(:)

        bi = int(B, int32); ki = int(key_size, int32); mnm = int(max_nm, int32)
        if (bi <= 0) return
        d_heads = 2 * ki + 16
        call c_f_pointer(heads_ptr, heads, [d_heads, 64, bi])
        call c_f_pointer(b_heads_ptr, b_heads, [d_heads])
        call c_f_pointer(val_gamma_ptr, val_gamma, [8])
        call c_f_pointer(val_beta_ptr, val_beta, [8])
        call c_f_pointer(val_fc1_w_ptr, val_fc1_w, [512, 128])
        call c_f_pointer(val_fc1_b_ptr, val_fc1_b, [128])
        call c_f_pointer(val_fc2_w_ptr, val_fc2_w, [128, 3])
        call c_f_pointer(val_fc2_b_ptr, val_fc2_b, [3])
        call c_f_pointer(ids_ptr, ids, [MAX_LEGAL, bi])
        call c_f_pointer(n_moves_ptr, n_moves, [bi])
        call c_f_pointer(priors_ptr, priors, [mnm, bi])
        call c_f_pointer(values_ptr, values, [bi])
        call v2_heads_legal(bi, ki, heads, b_heads, val_gamma, val_beta, &
                            val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b, &
                            ids, n_moves, mnm, priors, values, int(n_threads, int32))
    end subroutine f_v2_heads_legal

    subroutine f_v2_heads_full(B, key_size, heads_ptr, b_heads_ptr, val_gamma_ptr, val_beta_ptr, &
                               val_fc1_w_ptr, val_fc1_b_ptr, val_fc2_w_ptr, val_fc2_b_ptr, &
                               policy_ptr, wdl_ptr, n_threads) &
            bind(C, name="f_v2_heads_full")
        integer(c_int32_t), value :: B, key_size, n_threads
        type(c_ptr), value :: heads_ptr, b_heads_ptr, val_gamma_ptr, val_beta_ptr
        type(c_ptr), value :: val_fc1_w_ptr, val_fc1_b_ptr, val_fc2_w_ptr, val_fc2_b_ptr
        type(c_ptr), value :: policy_ptr, wdl_ptr

        integer(int32) :: bi, ki, d_heads
        real(c_float), pointer :: heads(:, :, :), b_heads(:), val_gamma(:), val_beta(:)
        real(c_float), pointer :: val_fc1_w(:, :), val_fc1_b(:), val_fc2_w(:, :), val_fc2_b(:)
        real(c_float), pointer :: policy(:, :), wdl(:, :)

        bi = int(B, int32); ki = int(key_size, int32)
        if (bi <= 0) return
        d_heads = 2 * ki + 16
        call c_f_pointer(heads_ptr, heads, [d_heads, 64, bi])
        call c_f_pointer(b_heads_ptr, b_heads, [d_heads])
        call c_f_pointer(val_gamma_ptr, val_gamma, [8])
        call c_f_pointer(val_beta_ptr, val_beta, [8])
        call c_f_pointer(val_fc1_w_ptr, val_fc1_w, [512, 128])
        call c_f_pointer(val_fc1_b_ptr, val_fc1_b, [128])
        call c_f_pointer(val_fc2_w_ptr, val_fc2_w, [128, 3])
        call c_f_pointer(val_fc2_b_ptr, val_fc2_b, [3])
        call c_f_pointer(policy_ptr, policy, [1880, bi])
        call c_f_pointer(wdl_ptr, wdl, [3, bi])
        call v2_heads_full(bi, ki, heads, b_heads, val_gamma, val_beta, &
                           val_fc1_w, val_fc1_b, val_fc2_w, val_fc2_b, &
                           policy, wdl, int(n_threads, int32))
    end subroutine f_v2_heads_full

    ! --- Competitive single-tree UCI MCTS engine ---

    type(c_ptr) function f_uci_create() bind(C, name="f_uci_create")
        type(UCISearch), pointer :: ctx

        allocate(ctx)
        call uci_create(ctx)
        f_uci_create = c_loc(ctx)
    end function f_uci_create

    subroutine f_uci_destroy(ctx_ptr) bind(C, name="f_uci_destroy")
        type(c_ptr), value :: ctx_ptr
        type(UCISearch), pointer :: ctx

        call c_f_pointer(ctx_ptr, ctx)
        call uci_destroy(ctx)
        deallocate(ctx)
    end subroutine f_uci_destroy

    subroutine f_uci_new_game(ctx_ptr) bind(C, name="f_uci_new_game")
        type(c_ptr), value :: ctx_ptr
        type(UCISearch), pointer :: ctx

        call c_f_pointer(ctx_ptr, ctx)
        call uci_new_game(ctx)
    end subroutine f_uci_new_game

    integer(c_int32_t) function f_uci_set_position(ctx_ptr, fen_ptr, fen_len, moves_ptr, n_moves) &
            bind(C, name="f_uci_set_position")
        type(c_ptr), value :: ctx_ptr, fen_ptr, moves_ptr
        integer(c_int32_t), value :: fen_len, n_moves

        type(UCISearch), pointer :: ctx
        character(kind=c_char), pointer :: fen_c(:), moves_c(:)
        character(len=256) :: fen_f
        character(len=:), allocatable :: moves_f
        integer(int32) :: i, fl, nm, err

        call c_f_pointer(ctx_ptr, ctx)
        fl = int(fen_len, int32)
        nm = int(n_moves, int32)
        fen_f = ' '
        if (fl > 0) then
            if (fl > 256) then
                f_uci_set_position = 1_c_int32_t
                return
            end if
            call c_f_pointer(fen_ptr, fen_c, [fl])
            do i = 1, fl
                fen_f(i:i) = fen_c(i)
            end do
        end if
        if (nm > 0) then
            allocate(character(len=nm * 8) :: moves_f)
            call c_f_pointer(moves_ptr, moves_c, [nm * 8])
            do i = 1, nm * 8
                moves_f(i:i) = moves_c(i)
            end do
            call uci_set_position(ctx, fen_f, fl, moves_f, nm, err)
            deallocate(moves_f)
        else
            call uci_set_position(ctx, fen_f, fl, '', 0, err)
        end if
        f_uci_set_position = int(err, c_int32_t)
    end function f_uci_set_position

    subroutine f_uci_position_info(ctx_ptr, turn_out, n_legal_out, first_uci_out, first_len_out, root_total_out) &
            bind(C, name="f_uci_position_info")
        type(c_ptr), value :: ctx_ptr
        integer(c_int32_t), intent(out) :: turn_out, n_legal_out, first_len_out, root_total_out
        character(kind=c_char), intent(out) :: first_uci_out(8)

        type(UCISearch), pointer :: ctx
        integer(int32) :: turn, n_legal, flen, rtot, i
        character(len=8) :: fuci

        call c_f_pointer(ctx_ptr, ctx)
        call uci_position_info(ctx, turn, n_legal, fuci, flen, rtot)
        turn_out = int(turn, c_int32_t)
        n_legal_out = int(n_legal, c_int32_t)
        first_len_out = int(flen, c_int32_t)
        root_total_out = int(rtot, c_int32_t)
        do i = 1, 8
            first_uci_out(i) = fuci(i:i)
        end do
    end subroutine f_uci_position_info

    subroutine f_uci_collect_batch(ctx_ptr, max_batch, remaining_node_limit, states_ptr, ids_ptr, nm_ptr, &
                                   actual_batch_out, terminals_out, deepest_out, mate_found_out, done_out) &
            bind(C, name="f_uci_collect_batch")
        type(c_ptr), value :: ctx_ptr, states_ptr, ids_ptr, nm_ptr
        integer(c_int32_t), value :: max_batch, remaining_node_limit
        integer(c_int32_t), intent(out) :: actual_batch_out, terminals_out, deepest_out, mate_found_out, done_out

        type(UCISearch), pointer :: ctx
        integer(c_int8_t), pointer :: states(:, :)
        integer(c_int16_t), pointer :: ids(:, :)
        integer(c_int32_t), pointer :: nm(:)
        integer(int32) :: mb, ab, tb, dp, mf, dn

        call c_f_pointer(ctx_ptr, ctx)
        mb = int(max_batch, int32)
        call c_f_pointer(states_ptr, states, [STATE_BYTES, mb])
        call c_f_pointer(ids_ptr, ids, [MAX_LEGAL, mb])
        call c_f_pointer(nm_ptr, nm, [mb])
        call uci_collect_batch(ctx, mb, int(remaining_node_limit, int32), states, ids, nm, ab, tb, dp, mf, dn)
        actual_batch_out = int(ab, c_int32_t)
        terminals_out = int(tb, c_int32_t)
        deepest_out = int(dp, c_int32_t)
        mate_found_out = int(mf, c_int32_t)
        done_out = int(dn, c_int32_t)
    end subroutine f_uci_collect_batch

    subroutine f_uci_accept_batch(ctx_ptr, stride, count, priors_ptr, values_ptr) &
            bind(C, name="f_uci_accept_batch")
        type(c_ptr), value :: ctx_ptr, priors_ptr, values_ptr
        integer(c_int32_t), value :: stride, count

        type(UCISearch), pointer :: ctx
        real(c_float), pointer :: priors(:, :), values(:)
        integer(int32) :: st, cnt

        call c_f_pointer(ctx_ptr, ctx)
        st = int(stride, int32); cnt = int(count, int32)
        if (cnt <= 0) return
        call c_f_pointer(priors_ptr, priors, [st, cnt])
        call c_f_pointer(values_ptr, values, [cnt])
        call uci_accept_batch(ctx, st, cnt, priors, values)
    end subroutine f_uci_accept_batch

    subroutine f_uci_best_move(ctx_ptr, uci_out, uci_len_out, root_total_out, best_n_out, &
                               best_q_out, pv_out, pv_len_out) bind(C, name="f_uci_best_move")
        type(c_ptr), value :: ctx_ptr
        character(kind=c_char), intent(out) :: uci_out(8), pv_out(MAX_PV_BYTES)
        integer(c_int32_t), intent(out) :: uci_len_out, root_total_out, best_n_out, pv_len_out
        real(c_float), intent(out) :: best_q_out

        type(UCISearch), pointer :: ctx
        character(len=8) :: fuci
        character(len=MAX_PV_BYTES) :: fpv
        integer(int32) :: ulen, rtot, bn, plen, i
        real(real32) :: bq

        call c_f_pointer(ctx_ptr, ctx)
        call uci_best_move(ctx, fuci, ulen, rtot, bn, bq, fpv, plen)
        uci_len_out = int(ulen, c_int32_t)
        root_total_out = int(rtot, c_int32_t)
        best_n_out = int(bn, c_int32_t)
        best_q_out = real(bq, c_float)
        pv_len_out = int(plen, c_int32_t)
        do i = 1, 8
            uci_out(i) = fuci(i:i)
        end do
        do i = 1, MAX_PV_BYTES
            pv_out(i) = fpv(i:i)
        end do
    end subroutine f_uci_best_move

    subroutine f_uci_root_stats(ctx_ptr, max_out, n_out, ucis_ptr, visits_ptr, priors_ptr, qs_ptr, &
                                root_total_out, mate_idx_out) bind(C, name="f_uci_root_stats")
        type(c_ptr), value :: ctx_ptr, ucis_ptr, visits_ptr, priors_ptr, qs_ptr
        integer(c_int32_t), value :: max_out
        integer(c_int32_t), intent(out) :: n_out, root_total_out, mate_idx_out

        type(UCISearch), pointer :: ctx
        character(kind=c_char), pointer :: ucis_c(:, :)
        integer(c_int32_t), pointer :: visits_p(:)
        real(c_float), pointer :: priors_p(:), qs_p(:)
        character(len=8) :: ucis_f(MAX_LEGAL)
        integer(int32) :: visits_f(MAX_LEGAL)
        real(real32) :: priors_f(MAX_LEGAL), qs_f(MAX_LEGAL)
        integer(int32) :: mo, nout, rtot, midx, k, j

        call c_f_pointer(ctx_ptr, ctx)
        mo = min(int(max_out, int32), MAX_LEGAL)
        if (mo <= 0) then
            n_out = 0_c_int32_t
            root_total_out = int(ctx%nodes(ctx%root)%total, c_int32_t)
            mate_idx_out = -1_c_int32_t
            return
        end if

        call uci_root_stats(ctx, mo, nout, ucis_f, visits_f, priors_f, qs_f, rtot, midx)

        call c_f_pointer(ucis_ptr, ucis_c, [8, mo])
        call c_f_pointer(visits_ptr, visits_p, [mo])
        call c_f_pointer(priors_ptr, priors_p, [mo])
        call c_f_pointer(qs_ptr, qs_p, [mo])

        do k = 1, nout
            do j = 1, 8
                ucis_c(j, k) = ucis_f(k)(j:j)
            end do
            visits_p(k) = int(visits_f(k), c_int32_t)
            priors_p(k) = real(priors_f(k), c_float)
            qs_p(k) = real(qs_f(k), c_float)
        end do

        n_out = int(nout, c_int32_t)
        root_total_out = int(rtot, c_int32_t)
        mate_idx_out = int(midx, c_int32_t)
    end subroutine f_uci_root_stats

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
